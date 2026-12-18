"""Minimal-infeasibility certificates (irreducible infeasible subsystems; lean/Custodes/Optimization/IIS.lean,
on F1).

Registered into specs.SPECS and specs.PRODUCERS by the block at the end of specs.py, so the registry keeps
one entry point. Data layout of Q.lp_iis:

    A       m x n exact rationals (m, n >= 1): the F1 system A x <= b, x >= 0
    b       m exact rationals
    rows    the claimed IIS: row indices, strictly increasing, each in [0, m), at least one
    farkas  m exact rationals; the kernel checks y >= 0, y = 0 outside `rows`, y^T A >= 0, b.y < 0
    points  one vector of n exact rationals per entry of `rows`, in the same order; the k-th point must
            satisfy x >= 0 and every listed row except rows[k] (the kernel checks it)

Value checks (signs, the support of `farkas`, the strict b.y < 0, every point against every kept row) are
left to the kernel on purpose, so a corrupted value reaches it and is REJECTed there. The decoder refuses
shape only: a row index out of range, repeated or out of order, and a missing or extra point. The kernel's
own checker refuses an out-of-range or repeated index as well, so those faults are caught twice.

The x >= 0 background is part of the claim and never removed. An IIS certificate states that this set of
rows is infeasible and that every one of its rows is needed; it does not state that it is the only IIS of
the system, nor the smallest.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction as F
from typing import TypedDict

from . import iis
from .schema import QMat, SchemaError, dec_mat, dec_q, dec_vec, enc_q, is_list
from .specs import LP, Data, Produced, Spec, TypedSpec, lmat, lq, lvec, mtype

IS = "Custodes.IIS."
_ON = IS + "FeasibleOn (" + LP + "rm A) (" + LP + "rv b) "


def decode_system(data: Data) -> tuple[QMat, list[F], int, int]:
    """A (m x n, m, n >= 1) and b (m), as the F1 specs read them."""
    A = dec_mat(data.get("A"), dec_q)
    m = len(A)
    n = len(A[0]) if A else 0
    if m == 0 or n == 0:
        raise SchemaError("A must have at least one row and one column")
    return A, dec_vec(data.get("b"), dec_q, m), m, n


def decode_rows(v: object, m: int) -> list[int]:
    """Row indices: a nonempty list of JSON integers (not bools), strictly increasing, each in [0, m)."""
    if not is_list(v) or not v:
        raise SchemaError("rows must be a nonempty list of row indices")
    out: list[int] = []
    for k, r in enumerate(v):
        if not isinstance(r, int) or isinstance(r, bool) or not 0 <= r < m:
            raise SchemaError(f"rows[{k}] must be an integer in [0, {m}), got {r!r}")
        if out and r <= out[-1]:
            raise SchemaError(f"rows must be strictly increasing (rows[{k}] = {r} after {out[-1]})")
        out.append(r)
    return out


def decode_points(v: object, k: int, n: int) -> list[list[F]]:
    if not is_list(v) or len(v) != k:
        raise SchemaError(f"points must list one point per row of rows ({k} points)")
    return [dec_vec(p, dec_q, n) for p in v]


class IisD(TypedDict):
    A: QMat
    b: list[F]
    rows: list[int]
    y: list[F]
    pts: list[list[F]]
    m: int
    n: int


class QLpIis(TypedSpec[IisD]):
    """The listed rows form an irreducible infeasible subsystem of A x <= b, x >= 0: no real x >= 0 satisfies
    them, and removing any one of them leaves a real feasible point. Not a claim that this IIS is unique or
    smallest."""
    spec_id, field = "Q.lp_iis", "Q"
    check = IS + "checkIIS A b rows y pts"
    sound = IS + "iis_sound"
    statement = (f"(¬ ∃ x' : Fin {{n}} → ℝ, {_ON}({IS}rowSet rows) x') ∧ "
                 f"∀ j ∈ ({IS}rowSet rows : Finset (Fin {{m}})), "
                 f"∃ x' : Fin {{n}} → ℝ, {_ON}(({IS}rowSet rows).erase j) x'")

    def decode(self, data: Data) -> IisD:
        A, b, m, n = decode_system(data)
        rows = decode_rows(data.get("rows"), m)
        return {"A": A, "b": b, "rows": rows, "y": dec_vec(data.get("farkas"), dec_q, m),
                "pts": decode_points(data.get("points"), len(rows), n), "m": m, "n": n}

    def lean_defs(self, d: IisD) -> list[str]:
        m, n = d["m"], d["n"]
        pts = ", ".join(lvec(p, lq) for p in d["pts"])
        return [f"def A : {mtype(m, n, 'ℚ')} := {lmat(d['A'], lq, n)}",
                f"def b : Fin {m} → ℚ := {lvec(d['b'], lq)}",
                f"def y : Fin {m} → ℚ := {lvec(d['y'], lq)}",
            f"def rows : List ℕ := [{', '.join(str(r) for r in d['rows'])}]",
            f"def pts : List (Fin {n} → ℚ) := [{pts}]"]

    @staticmethod
    def produce(A: QMat, b: list[F], rows: Sequence[int] | None = None) -> Produced:
        """The certificate for `rows` (default: an IIS found by the deletion filter over every row)."""
        if not A or not A[0] or len(b) != len(A):
            raise SchemaError("A must be m x n with m, n >= 1 and b of length m")
        try:
            rs = iis.deletion_filter(A, b) if rows is None else sorted(set(rows))
            y, pts = iis.witness(A, b, rs)
        except ValueError as e:
            raise SchemaError(str(e)) from e
        return {"A": [[enc_q(t) for t in r] for r in A], "b": [enc_q(t) for t in b], "rows": rs, "farkas": [enc_q(t) for t in y],
                "points": [[enc_q(t) for t in p] for p in pts]}


def register(specs: dict[str, Spec], producers: dict[str, Callable[..., Produced]]) -> None:
    s = QLpIis()
    specs[s.spec_id] = s
    producers[s.spec_id] = QLpIis.produce
