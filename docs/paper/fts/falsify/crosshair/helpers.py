"""Typed access to the check-script helpers analysed by the CrossHair contracts (nothing is copied).

Every target script runs its checks only as the main program, so each is imported from its own directory:
  checks/fts_common.py, checks/check_matrix_sec1.py, checks/check_matrix_sec2.py, checks/check_matrix_sec3.py,
  checks/check_category_added.py, falsify/arb/fts_arb.py, falsify/pint/fts_pint.py, lean/check_axioms.py.
Importing them runs only their top-level definitions (fts_arb and fts_pint also set python-flint's working precision
to 200 bits, which these contracts rely on, and build their pint registry).

Every helper is handed out with a static type only after its run-time annotations have been compared with the
expected ones (`_matches`), so the TypeGuards below are checked narrowings, not casts; the data constants (Pauli
matrices, channel units, eta, the allowed axioms) are checked with isinstance.
Importing this module prints nothing and leaves the global `random` state unchanged; IMPORT_STDOUT and
IMPORT_RANDOM_OK record that (run_crosshair.py checks both in a plain interpreter: under beartype the type checks
themselves draw from the global random stream, so IMPORT_RANDOM_OK is only meaningful there).
"""
from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import os
import random
import sys
import typing
from collections.abc import Callable
from fractions import Fraction
from typing import TypeAlias, TypeGuard

import sympy as sp
from flint import acb, arb
from pint.facets.plain import PlainQuantity as Qty

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # docs/paper/fts
for _d in ("checks", os.path.join("falsify", "arb"), os.path.join("falsify", "pint"), "lean"):
    _p = os.path.join(ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

MatLike: TypeAlias = sp.MatrixBase | sp.Expr | sp.Basic | int
Mat1 = Callable[[MatLike], sp.Matrix]
Mat2 = Callable[[MatLike, MatLike], sp.Matrix]
Scal1 = Callable[[MatLike], sp.Expr]
Scal2 = Callable[[MatLike, MatLike], sp.Expr]
Bool1 = Callable[[MatLike], bool]
Bool2 = Callable[[MatLike, MatLike], bool]
Coords = Callable[[MatLike], list[sp.Expr]]
CoordsM = Callable[[sp.Matrix], list[sp.Expr]]
Herm = Callable[[sp.Expr | int, sp.Expr | int, sp.Expr | int, sp.Expr | int], sp.Matrix]
Blade = Callable[[list[sp.Matrix], tuple[int, ...]], sp.Matrix]
SU2 = Callable[[int, int, int, int, int], sp.Matrix]
ArbQ = Callable[[Fraction], arb]
ArbContains = Callable[[arb, Fraction], bool]
AcbContains = Callable[[acb, Fraction, Fraction], bool]
ArbSign = Callable[[arb], bool]
IntBall = Callable[[acb, int], bool]
PintQ = Callable[[Fraction | int, str], Qty]
PintFrac = Callable[[Qty], Fraction]
HasDim = Callable[[Qty, str], bool]
AlphaJ = Callable[[Qty], Qty]
Printed = Callable[[str], list[str]]
Reports = Callable[[str], dict[str, list[frozenset[str]]]]
Audit = Callable[[list[str], int, str], tuple[bool, list[str]]]
Coverage = Callable[[set[str], list[str]], tuple[bool, list[str]]]
Cited = Callable[[str, set[str]], set[str]]

ML = "sympy.matrices.matrixbase.MatrixBase | sympy.core.expr.Expr | sympy.core.basic.Basic | int"
MAT = "sympy.matrices.dense.MutableDenseMatrix"
EXPR = "sympy.core.expr.Expr"
EI = "sympy.core.expr.Expr | int"
QTY = "pint.facets.plain.quantity.PlainQuantity"


def _hints(f: object) -> dict[str, str]:
    """Run-time annotations of f (aliases resolved in f's module), as `inspect.formatannotation` strings."""
    if not callable(f):
        return {}
    hints: dict[str, object] = typing.get_type_hints(f)
    return {k: inspect.formatannotation(v) for k, v in hints.items()}


def _matches(f: object, expected: dict[str, str]) -> bool:
    return callable(f) and _hints(f) == expected


def is_mat1(f: object, p: str) -> TypeGuard[Mat1]:
    return _matches(f, {p: ML, "return": MAT})


def is_mat2(f: object, p: str, q: str) -> TypeGuard[Mat2]:
    return _matches(f, {p: ML, q: ML, "return": MAT})


def is_scal1(f: object, p: str) -> TypeGuard[Scal1]:
    return _matches(f, {p: ML, "return": EXPR})


def is_scal2(f: object, p: str, q: str) -> TypeGuard[Scal2]:
    return _matches(f, {p: ML, q: ML, "return": EXPR})


def is_bool1(f: object, p: str) -> TypeGuard[Bool1]:
    return _matches(f, {p: ML, "return": "bool"})


def is_bool2(f: object, p: str, q: str) -> TypeGuard[Bool2]:
    return _matches(f, {p: ML, q: ML, "return": "bool"})


def is_coords(f: object, p: str) -> TypeGuard[Coords]:
    return _matches(f, {p: ML, "return": f"list[{EXPR}]"})


def is_coords_m(f: object, p: str) -> TypeGuard[CoordsM]:
    return _matches(f, {p: MAT, "return": f"list[{EXPR}]"})


def is_herm(f: object) -> TypeGuard[Herm]:
    return _matches(f, {"t": EI, "x": EI, "y": EI, "z": EI, "return": MAT})


def is_blade(f: object) -> TypeGuard[Blade]:
    return _matches(f, {"phi": f"list[{MAT}]", "s": "tuple[int, ...]", "return": MAT})


def is_su2(f: object) -> TypeGuard[SU2]:
    return _matches(f, {"p": "int", "q": "int", "r": "int", "s": "int", "n": "int", "return": MAT})


def is_arb_q(f: object) -> TypeGuard[ArbQ]:
    return _matches(f, {"x": "fractions.Fraction", "return": "flint.types.arb.arb"})


def is_arb_contains(f: object) -> TypeGuard[ArbContains]:
    return _matches(f, {"b": "flint.types.arb.arb", "x": "fractions.Fraction", "return": "bool"})


def is_acb_contains(f: object) -> TypeGuard[AcbContains]:
    return _matches(f, {"b": "flint.types.acb.acb", "re": "fractions.Fraction", "im": "fractions.Fraction",
                        "return": "bool"})


def is_arb_sign(f: object) -> TypeGuard[ArbSign]:
    return _matches(f, {"b": "flint.types.arb.arb", "return": "bool"})


def is_int_ball(f: object) -> TypeGuard[IntBall]:
    return _matches(f, {"z": "flint.types.acb.acb", "n": "int", "return": "bool"})


def is_pint_q(f: object) -> TypeGuard[PintQ]:
    return _matches(f, {"x": "fractions.Fraction | int", "unit": "str", "return": QTY})


def is_pint_frac(f: object) -> TypeGuard[PintFrac]:
    return _matches(f, {"x": QTY, "return": "fractions.Fraction"})


def is_has_dim(f: object) -> TypeGuard[HasDim]:
    return _matches(f, {"x": QTY, "dim": "str", "return": "bool"})


def is_alpha_j(f: object) -> TypeGuard[AlphaJ]:
    return _matches(f, {"J": QTY, "return": QTY})


def is_printed(f: object) -> TypeGuard[Printed]:
    return _matches(f, {"lean_source": "str", "return": "list[str]"})


def is_reports(f: object) -> TypeGuard[Reports]:
    return _matches(f, {"output": "str", "return": "dict[str, list[frozenset[str]]]"})


def is_audit(f: object) -> TypeGuard[Audit]:
    return _matches(f, {"expected": "list[str]", "rc": "int", "output": "str", "return": "tuple[bool, list[str]]"})


def is_coverage(f: object) -> TypeGuard[Coverage]:
    return _matches(f, {"cited": "set[str]", "printed": "list[str]", "return": "tuple[bool, list[str]]"})


def is_cited(f: object) -> TypeGuard[Cited]:
    return _matches(f, {"text": "str", "lib": "set[str]", "return": "set[str]"})


def imported(module: str, name: str) -> object:
    """Attribute `name` of an imported (guarded) check script."""
    mod = importlib.import_module(module)
    found: object = vars(mod)[name]
    return found


class HelperTypeError(TypeError):
    pass


def _mats(v: object, n: int, label: str) -> list[sp.Matrix]:
    """A list of n sympy 2x2 matrices (data constant of a check script)."""
    if isinstance(v, list) and len(v) == n and all(isinstance(m, sp.Matrix) and m.shape == (2, 2) for m in v):
        return [m for m in v if isinstance(m, sp.Matrix)]
    raise HelperTypeError(label)


def _mat(v: object, label: str) -> sp.Matrix:
    if isinstance(v, sp.Matrix):
        return v
    raise HelperTypeError(label)


def _strset(v: object, label: str) -> frozenset[str]:
    if isinstance(v, frozenset) and all(isinstance(s, str) for s in v):
        return frozenset(s for s in v if isinstance(s, str))
    raise HelperTypeError(label)


_rs0 = random.getstate()
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    _fc = {n: imported("fts_common", n) for n in ("coords", "herm", "det", "adj", "tr", "dag", "mink", "meq", "kron",
                                                   "lorentz_matrix", "SIG", "SIG4", "EU", "ONE", "ETA")}
    _s1 = {n: imported("check_matrix_sec1", n) for n in ("blade", "real_coords", "herm_coords_of")}
    _s2 = {n: imported("check_matrix_sec2", n) for n in ("su2_exact", "is_psd2", "hcoords")}
    _s3 = {n: imported("check_matrix_sec3", n) for n in ("ad_matrix", "kappa_c", "kappa_r", "wedge", "gram_det")}
    _ca = {n: imported("check_category_added", n) for n in ("unitary_from",)}
    _ar = {n: imported("fts_arb", n) for n in ("q", "contains_exact", "acb_contains", "pos", "neg", "is_integer_ball")}
    _pi = {n: imported("fts_pint", n) for n in ("q", "frac", "has_dim", "alpha_J")}
    _ax = {n: imported("check_axioms", n) for n in ("printed_names", "parse_reports", "audit", "coverage", "cited_in",
                                                     "ALLOWED", "NOT_CITATIONS", "EXTRA_PRINTS")}
IMPORT_STDOUT: str = _buf.getvalue()
IMPORT_RANDOM_OK: bool = random.getstate() == _rs0


def _p_mat1(f: object, p: str, label: str) -> Mat1:
    if is_mat1(f, p):
        return f
    raise HelperTypeError(label)


def _p_mat2(f: object, p: str, q: str, label: str) -> Mat2:
    if is_mat2(f, p, q):
        return f
    raise HelperTypeError(label)


def _p_scal1(f: object, p: str, label: str) -> Scal1:
    if is_scal1(f, p):
        return f
    raise HelperTypeError(label)


def _p_scal2(f: object, p: str, q: str, label: str) -> Scal2:
    if is_scal2(f, p, q):
        return f
    raise HelperTypeError(label)


def _p_bool1(f: object, p: str, label: str) -> Bool1:
    if is_bool1(f, p):
        return f
    raise HelperTypeError(label)


def _p_bool2(f: object, p: str, q: str, label: str) -> Bool2:
    if is_bool2(f, p, q):
        return f
    raise HelperTypeError(label)


def _p_coords(f: object, p: str, label: str) -> Coords:
    if is_coords(f, p):
        return f
    raise HelperTypeError(label)


def _p_coords_m(f: object, p: str, label: str) -> CoordsM:
    if is_coords_m(f, p):
        return f
    raise HelperTypeError(label)


def _p_herm(f: object) -> Herm:
    if is_herm(f):
        return f
    raise HelperTypeError("fts_common.herm")


def _p_blade(f: object) -> Blade:
    if is_blade(f):
        return f
    raise HelperTypeError("check_matrix_sec1.blade")


def _p_su2(f: object, label: str) -> SU2:
    if is_su2(f):
        return f
    raise HelperTypeError(label)


def _p_arb_q(f: object) -> ArbQ:
    if is_arb_q(f):
        return f
    raise HelperTypeError("fts_arb.q")


def _p_arb_contains(f: object) -> ArbContains:
    if is_arb_contains(f):
        return f
    raise HelperTypeError("fts_arb.contains_exact")


def _p_acb_contains(f: object) -> AcbContains:
    if is_acb_contains(f):
        return f
    raise HelperTypeError("fts_arb.acb_contains")


def _p_arb_sign(f: object, label: str) -> ArbSign:
    if is_arb_sign(f):
        return f
    raise HelperTypeError(label)


def _p_int_ball(f: object) -> IntBall:
    if is_int_ball(f):
        return f
    raise HelperTypeError("fts_arb.is_integer_ball")


def _p_pint_q(f: object) -> PintQ:
    if is_pint_q(f):
        return f
    raise HelperTypeError("fts_pint.q")


def _p_pint_frac(f: object) -> PintFrac:
    if is_pint_frac(f):
        return f
    raise HelperTypeError("fts_pint.frac")


def _p_has_dim(f: object) -> HasDim:
    if is_has_dim(f):
        return f
    raise HelperTypeError("fts_pint.has_dim")


def _p_alpha_j(f: object) -> AlphaJ:
    if is_alpha_j(f):
        return f
    raise HelperTypeError("fts_pint.alpha_J")


def _p_printed(f: object) -> Printed:
    if is_printed(f):
        return f
    raise HelperTypeError("check_axioms.printed_names")


def _p_reports(f: object) -> Reports:
    if is_reports(f):
        return f
    raise HelperTypeError("check_axioms.parse_reports")


def _p_audit(f: object) -> Audit:
    if is_audit(f):
        return f
    raise HelperTypeError("check_axioms.audit")


def _p_coverage(f: object) -> Coverage:
    if is_coverage(f):
        return f
    raise HelperTypeError("check_axioms.coverage")


def _p_cited(f: object) -> Cited:
    if is_cited(f):
        return f
    raise HelperTypeError("check_axioms.cited_in")


# checks/fts_common.py
coords: Coords = _p_coords(_fc["coords"], "X", "fts_common.coords")
herm: Herm = _p_herm(_fc["herm"])
det: Scal1 = _p_scal1(_fc["det"], "M", "fts_common.det")
adj: Mat1 = _p_mat1(_fc["adj"], "M", "fts_common.adj")
tr: Scal1 = _p_scal1(_fc["tr"], "M", "fts_common.tr")
dag: Mat1 = _p_mat1(_fc["dag"], "M", "fts_common.dag")
mink: Scal2 = _p_scal2(_fc["mink"], "X", "Y", "fts_common.mink")
meq: Bool2 = _p_bool2(_fc["meq"], "A", "B", "fts_common.meq")
kron: Mat2 = _p_mat2(_fc["kron"], "A", "B", "fts_common.kron")
lorentz_matrix: Mat1 = _p_mat1(_fc["lorentz_matrix"], "G", "fts_common.lorentz_matrix")
SIG: list[sp.Matrix] = _mats(_fc["SIG"], 3, "fts_common.SIG")
SIG4: list[sp.Matrix] = _mats(_fc["SIG4"], 4, "fts_common.SIG4")
EU: list[sp.Matrix] = _mats(_fc["EU"], 4, "fts_common.EU")
ONE: sp.Matrix = _mat(_fc["ONE"], "fts_common.ONE")
ETA: sp.Matrix = _mat(_fc["ETA"], "fts_common.ETA")
# checks/check_matrix_sec1.py
blade: Blade = _p_blade(_s1["blade"])
real_coords: CoordsM = _p_coords_m(_s1["real_coords"], "M", "check_matrix_sec1.real_coords")
herm_coords_of: CoordsM = _p_coords_m(_s1["herm_coords_of"], "M", "check_matrix_sec1.herm_coords_of")
# checks/check_matrix_sec2.py
su2_exact: SU2 = _p_su2(_s2["su2_exact"], "check_matrix_sec2.su2_exact")
is_psd2: Bool1 = _p_bool1(_s2["is_psd2"], "X", "check_matrix_sec2.is_psd2")
hcoords: Coords = _p_coords(_s2["hcoords"], "X", "check_matrix_sec2.hcoords")
# checks/check_matrix_sec3.py
ad_matrix: Mat1 = _p_mat1(_s3["ad_matrix"], "A", "check_matrix_sec3.ad_matrix")
kappa_c: Scal2 = _p_scal2(_s3["kappa_c"], "A", "B", "check_matrix_sec3.kappa_c")
kappa_r: Scal2 = _p_scal2(_s3["kappa_r"], "A", "B", "check_matrix_sec3.kappa_r")
wedge: Mat2 = _p_mat2(_s3["wedge"], "U", "V", "check_matrix_sec3.wedge")
gram_det: Scal2 = _p_scal2(_s3["gram_det"], "U", "V", "check_matrix_sec3.gram_det")
# checks/check_category_added.py
unitary_from: SU2 = _p_su2(_ca["unitary_from"], "check_category_added.unitary_from")
# falsify/arb/fts_arb.py
arb_q: ArbQ = _p_arb_q(_ar["q"])
contains_exact: ArbContains = _p_arb_contains(_ar["contains_exact"])
acb_contains: AcbContains = _p_acb_contains(_ar["acb_contains"])
pos: ArbSign = _p_arb_sign(_ar["pos"], "fts_arb.pos")
neg: ArbSign = _p_arb_sign(_ar["neg"], "fts_arb.neg")
is_integer_ball: IntBall = _p_int_ball(_ar["is_integer_ball"])
# falsify/pint/fts_pint.py
pint_q: PintQ = _p_pint_q(_pi["q"])
frac: PintFrac = _p_pint_frac(_pi["frac"])
has_dim: HasDim = _p_has_dim(_pi["has_dim"])
alpha_J: AlphaJ = _p_alpha_j(_pi["alpha_J"])
# lean/check_axioms.py
printed_names: Printed = _p_printed(_ax["printed_names"])
parse_reports: Reports = _p_reports(_ax["parse_reports"])
audit: Audit = _p_audit(_ax["audit"])
coverage: Coverage = _p_coverage(_ax["coverage"])
cited_in: Cited = _p_cited(_ax["cited_in"])
ALLOWED: frozenset[str] = _strset(_ax["ALLOWED"], "check_axioms.ALLOWED")
NOT_CITATIONS: frozenset[str] = _strset(_ax["NOT_CITATIONS"], "check_axioms.NOT_CITATIONS")
EXTRA_PRINTS: frozenset[str] = _strset(_ax["EXTRA_PRINTS"], "check_axioms.EXTRA_PRINTS")
