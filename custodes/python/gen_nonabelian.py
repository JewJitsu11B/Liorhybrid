"""Generate `lean/Custodes/Algebra/NonAbelianExamples.lean`: nonabelian gluing in S₃ = D₃.

Group elements are Mathlib's `DihedralGroup 3`: `r k` (rotation) and `sr k` (reflection), with
r i * r j = r (i+j), r i * sr j = sr (j-i), sr i * r j = sr (i+j), sr i * sr j = r (j-i).

Spaces:
* circle: 3 vertices, 3 edges (nerve of a 3-set cover of S¹);
* torus: the 3×3 triangulated torus, vertex (x, y) ↦ 3x + y, edges and triangles oriented by
  vertex number. A flat bundle with commuting holonomies (a, b) around the two cycles has the
  cocycle g u v = a^wx b^wy, where (wx, wy) counts how often the edge u → v wraps around.
Usage: python3 gen_nonabelian.py > ../lean/Custodes/Algebra/NonAbelianExamples.lean
"""
from __future__ import annotations

from itertools import product

N3 = 3

El = tuple[str, int]                     # ("r", k) rotation or ("sr", k) reflection in D₃
Edge = tuple[int, int]
Tri = tuple[int, int, int]
Loop = list[tuple[int, bool]]            # (next vertex, edge traversed forwards)
Cocycle = dict[Edge, El]


def mul(a: El, b: El) -> El:
    (s, i), (t, j) = a, b
    if s == "r" and t == "r":
        return ("r", (i + j) % N3)
    if s == "r" and t == "sr":
        return ("sr", (j - i) % N3)
    if s == "sr" and t == "r":
        return ("sr", (i + j) % N3)
    return ("r", (j - i) % N3)


ONE: El = ("r", 0)


def inv(a: El) -> El:
    return ("r", (-a[1]) % N3) if a[0] == "r" else a


def power(a: El, k: int) -> El:
    out = ONE
    for _ in range(abs(k)):
        out = mul(out, a if k > 0 else inv(a))
    return out


def lean_el(a: El) -> str:
    return f"{a[0]} {a[1]}"


# ---- spaces -------------------------------------------------------------------------------------
CIRCLE_E: list[Edge] = [(0, 1), (1, 2), (0, 2)]
CIRCLE_T: list[Tri] = []


def torus() -> tuple[list[Edge], list[Tri]]:
    def v(x: int, y: int) -> int:
        return 3 * (x % 3) + (y % 3)
    edge_set: set[Edge] = set()
    tri_set: set[Tri] = set()
    for x, y in product(range(3), repeat=2):
        for dx, dy in [(1, 0), (0, 1), (1, 1)]:
            p, q = sorted((v(x, y), v(x + dx, y + dy)))
            edge_set.add((p, q))
        for tri in [(v(x, y), v(x + 1, y), v(x + 1, y + 1)), (v(x, y), v(x, y + 1), v(x + 1, y + 1))]:
            a, b, c = sorted(tri)
            tri_set.add((a, b, c))
    edges, tris = sorted(edge_set), sorted(tri_set)
    assert (len(edges), len(tris)) == (27, 18)
    for i, j, k in tris:
        assert {(i, j), (j, k), (i, k)} <= set(edges)
    return edges, tris


TORUS_E, TORUS_T = torus()


def flat_torus(a: El, b: El) -> Cocycle:
    """Cocycle with holonomy a around x and b around y (a, b must commute)."""
    assert mul(a, b) == mul(b, a)
    g: Cocycle = {}
    for u, w in TORUS_E:
        xu, yu, xw, yw = u // 3, u % 3, w // 3, w % 3
        for dx, dy in [(1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1)]:
            if ((xu + dx) % 3, (yu + dy) % 3) == (xw, yw):
                wx, wy = (xu + dx - xw) // 3, (yu + dy - yw) // 3
                g[(u, w)] = mul(power(a, wx), power(b, wy))
                break
        else:
            raise AssertionError((u, w))
    for i, j, k in TORUS_T:
        assert mul(g[(i, j)], g[(j, k)]) == g[(i, k)], (i, j, k)
    return g


def hol(g: Cocycle, a: int, path: Loop) -> El:
    out = ONE
    for b, f in path:
        out = mul(out, g[(a, b)] if f else inv(g[(b, a)]))
        a = b
    return out


LOOP_X: Loop = [(3, True), (6, True), (0, False)]    # (0,0) → (1,0) → (2,0) → (0,0)
LOOP_Y: Loop = [(1, True), (2, True), (0, False)]    # (0,0) → (0,1) → (0,2) → (0,0)
LOOP_C: Loop = [(1, True), (2, True), (0, False)]    # around the circle

R1: El = ("r", 1)
R2: El = ("r", 2)
G1 = flat_torus(R1, R1)
G2 = flat_torus(R1, R2)
assert hol(G1, 0, LOOP_X) == R1 and hol(G1, 0, LOOP_Y) == R1
assert hol(G2, 0, LOOP_X) == R1 and hol(G2, 0, LOOP_Y) == R2
GC: Cocycle = {(0, 1): ("sr", 0), (1, 2): ("sr", 1), (0, 2): ONE}
assert hol(GC, 0, LOOP_C) == R1
ELEMS: list[El] = [("r", k) for k in range(3)] + [("sr", k) for k in range(3)]
# no single c conjugates (r1, r1) to (r1, r2)
assert not any(mul(mul(c, R1), inv(c)) == R1 and mul(mul(c, R1), inv(c)) == R2 for c in ELEMS)

# a gauge-trivial cocycle on the torus: g = h_u h_w⁻¹ for a fixed h
H3 = [ELEMS[(5 * i + 1) % 6] for i in range(9)]
G3 = {(u, w): mul(H3[u], inv(H3[w])) for u, w in TORUS_E}


def lean_table(name: str, n: int, g: Cocycle) -> str:
    body = ", ".join(f"(({u}, {w}), {lean_el(x)})" for (u, w), x in sorted(g.items()))
    return (f"def {name}_tbl : List ((Fin {n} × Fin {n}) × DihedralGroup 3) := [{body}]\n\n"
            f"def {name} (i j : Fin {n}) : DihedralGroup 3 := (({name}_tbl.lookup (i, j))).getD 1\n")


def lean_path(p: Loop) -> str:
    return "[" + ", ".join(f"({b}, {'true' if f else 'false'})" for b, f in p) + "]"


def main() -> None:
    def E(L: list[Edge]) -> str:
        return "[" + ", ".join(f"({a}, {b})" for a, b in L) + "]"

    def T(L: list[Tri]) -> str:
        return "[" + ", ".join(f"({a}, {b}, {c})" for a, b, c in L) + "]"
    h3 = "![" + ", ".join(lean_el(x) for x in H3) + "]"
    print(f'''import Custodes.Algebra.NonAbelian
import Mathlib.GroupTheory.SpecificGroups.Dihedral

/-! # Nonabelian gluing in S₃ = D₃: certified examples

GENERATED by `python/gen_nonabelian.py`; do not edit.

* **Circle.** The cocycle `circle_g` has holonomy `r 1` (a 3-cycle), so it is not trivial
  (`circle_obstructed`). Its abelian shadow, the sign `D₃ → ℤ/2`, is trivial (`circle_sign_trivial`):
  every abelian invariant of this bundle vanishes, the nonabelian obstruction does not.
* **Torus** (3×3 triangulation, 9/27/18 cells). Two flat bundles `torus_g1`, `torus_g2` with
  holonomies `(r 1, r 1)` and `(r 1, r 2)` around the two cycles. Loop by loop the holonomies are
  conjugate (`torus_x_conj`, `torus_y_conj`), so every single-loop gauge invariant (conjugacy class,
  trace in any representation) agrees. The bundles are still inequivalent (`torus_inequiv`): no
  single gauge change conjugates both holonomies at once. `torus_g3` is a gauge-trivial cocycle with
  its gauge certificate (`torus_g3_trivial`). -/

namespace Custodes.NonAbelian.Examples

open DihedralGroup Custodes.NonAbelian

/-! ## Circle -/

def circle : Nerve 3 := ⟨{E(CIRCLE_E)}, []⟩

{lean_table("circle_g", 3, GC)}
def circle_loop : List (Fin 3 × Bool) := {lean_path(LOOP_C)}

theorem circle_hol : hol circle_g 0 circle_loop = r 1 := by decide +kernel

theorem circle_obstructed : ¬ IsTrivial circle circle_g :=
  not_trivial_of_hol (a := 0) (p := circle_loop) (by decide +kernel) (by decide +kernel) (by rw [circle_hol]; decide +kernel)

/-- The sign homomorphism `D₃ → ℤ/2` (written multiplicatively). -/
def sgn : DihedralGroup 3 → Multiplicative (ZMod 2)
  | r _ => 1
  | sr _ => Multiplicative.ofAdd 1

theorem sgn_mul : ∀ a b : DihedralGroup 3, sgn (a * b) = sgn a * sgn b := by decide +kernel

theorem circle_sign_trivial : IsTrivial circle (fun i j => sgn (circle_g i j)) :=
  cohom_of_check (h := ![1, Multiplicative.ofAdd 1, 1]) (by decide +kernel)

/-! ## Torus -/

def torus : Nerve 9 := ⟨{E(TORUS_E)}, {T(TORUS_T)}⟩

theorem torus_wf : torus.WellFormed := wf_of_check (by decide +kernel)

{lean_table("torus_g1", 9, G1)}
{lean_table("torus_g2", 9, G2)}
{lean_table("torus_g3", 9, G3)}
def torus_x : List (Fin 9 × Bool) := {lean_path(LOOP_X)}
def torus_y : List (Fin 9 × Bool) := {lean_path(LOOP_Y)}

theorem torus_g1_flat : IsCocycle torus torus_g1 := cocycle_of_check (by decide +kernel)
theorem torus_g2_flat : IsCocycle torus torus_g2 := cocycle_of_check (by decide +kernel)
theorem torus_g3_flat : IsCocycle torus torus_g3 := cocycle_of_check (by decide +kernel)

theorem torus_g1_hol : hol torus_g1 0 torus_x = r 1 ∧ hol torus_g1 0 torus_y = r 1 := by
  decide +kernel
theorem torus_g2_hol : hol torus_g2 0 torus_x = r 1 ∧ hol torus_g2 0 torus_y = r 2 := by
  decide +kernel

/-- Around the first cycle the two bundles have conjugate (here equal) holonomy. -/
theorem torus_x_conj : ∃ c : DihedralGroup 3, c * hol torus_g1 0 torus_x * c⁻¹ =
    hol torus_g2 0 torus_x := ⟨1, by decide +kernel⟩

/-- Around the second cycle too: `sr 0` conjugates `r 1` to `r 2`. -/
theorem torus_y_conj : ∃ c : DihedralGroup 3, c * hol torus_g1 0 torus_y * c⁻¹ =
    hol torus_g2 0 torus_y := ⟨sr 0, by decide +kernel⟩

/-- **Inequivalent anyway.** No single gauge change carries one bundle to the other. -/
theorem torus_inequiv : ¬ Cohom torus torus_g1 torus_g2 :=
  not_cohom_of_check (a := 0) (ps := [torus_x, torus_y]) (by decide +kernel)

theorem torus_g1_obstructed : ¬ IsTrivial torus torus_g1 :=
  not_trivial_of_hol (a := 0) (p := torus_x) (by decide +kernel) (by decide +kernel)
    (by rw [torus_g1_hol.1]; decide +kernel)

theorem torus_g3_trivial : IsTrivial torus torus_g3 :=
  cohom_of_check (h := {h3}) (by decide +kernel)

end Custodes.NonAbelian.Examples''')


if __name__ == "__main__":
    main()
