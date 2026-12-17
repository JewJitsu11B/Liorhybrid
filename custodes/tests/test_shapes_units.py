"""Shape checks (jaxtyping + beartype) on python/check_marginal.py and unit checks (Pint) on
python/check_mediation_example.py.

check_marginal annotates its numpy arrays with jaxtyping shapes ("rows cols", "rows"). Those annotations
are inert when the script runs; here the module is imported through jaxtyping's import hook with beartype,
so every annotated function checks the shapes and dtypes it is called with: a matrix whose row count
differs from the vector's, a 1-D array where a matrix is expected, or an integer array where floats are
expected must raise, and the arrays the script really builds must pass.

check_mediation_example takes its cost slopes and thresholds as Pint quantities and strips the units at
`exact`. A bare number, a quantity of another dimension, and a rescaled unit (minutes for hours) must
raise pint.DimensionalityError; the declared units must pass and give the exact published interval.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_shapes_units.py -q
"""
from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Iterator
from fractions import Fraction as Fr
from pathlib import Path
from types import ModuleType

import beartype
import jaxtyping
import numpy as np
import pint
import pytest

# as in conftest.py (not imported: the type checkers do not put tests/ on the import path)
REPO = Path(__file__).resolve().parent.parent
PY_SRC = Path(os.environ.get("CUSTODES_PY_SRC", REPO / "python")).resolve()
MODULES = ("check_marginal", "check_mediation_example")


def gil_enabled() -> bool:
    if sys.version_info >= (3, 13):
        return sys._is_gil_enabled()
    return True   # interpreters before 3.13 always run with the GIL


def test_gil_stays_off_after_importing_the_checkers() -> None:
    # the three libraries are imported at the top of this file
    assert (jaxtyping.__name__, beartype.__name__, pint.__name__) == ("jaxtyping", "beartype", "pint")
    assert not gil_enabled(), "importing jaxtyping, beartype or pint re-enabled the GIL"


@pytest.fixture
def fresh(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Import the scripts from PY_SRC afresh (no cached module, no bytecode written) and forget them after."""
    monkeypatch.setenv("CUSTODES_TARGET_ROOT", str(REPO))
    monkeypatch.setattr(sys, "path", [str(PY_SRC), *sys.path])
    importlib.invalidate_caches()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    for name in MODULES:
        sys.modules.pop(name, None)
    yield
    for name in MODULES:
        sys.modules.pop(name, None)


# ---- jaxtyping shapes on check_marginal ---------------------------------------------------------------

# The scripts are imported by name at run time, so their attributes are Any to the type checkers. That is
# deliberate: the negative cases below pass wrong shapes and units on purpose, which a typed call would
# (rightly) refuse statically; here the run-time checks are under test.
def load(name: str) -> ModuleType:
    module = importlib.import_module(name)
    assert not gil_enabled(), f"importing {name} re-enabled the GIL"
    return module


def hooked_marginal() -> ModuleType:
    with jaxtyping.install_import_hook("check_marginal", "beartype.beartype"):
        return load("check_marginal")


def test_marginal_right_shapes_pass(fresh: None) -> None:
    cm = hooked_marginal()
    H = Fr(1, 2)
    M_path = cm.marg(3, cm.PATH)                          # 8 rows (2 contexts x 4 outcomes), 8 assignments
    p_path = [H, 0, 0, H, H, 0, 0, H]
    A, b = cm.float_matrix(M_path), cm.float_vector(p_path)
    assert A.shape == (8, 8) and b.shape == (8,)
    assert cm.lp_status(A, b) == 0                        # the path model glues
    M_tri = cm.marg(3, cm.TRI)                            # 12 rows, 8 assignments
    p_tri = [H, 0, 0, H, H, 0, 0, H, 0, H, H, 0]
    assert not cm.lp_feasible(M_tri, p_tri)               # Specker's triangle does not
    y = cm.farkas_from_lp(M_tri, p_tri)
    assert y is not None and len(y) == 12


def test_marginal_wrong_shapes_raise(fresh: None) -> None:
    cm = hooked_marginal()
    A = cm.float_matrix(cm.marg(3, cm.TRI))               # (12, 8)
    p = np.zeros(12)
    with pytest.raises(jaxtyping.TypeCheckError):
        cm.lp_status(A, np.zeros(7))                      # rows: 12 in the matrix, 7 in the vector
    with pytest.raises(jaxtyping.TypeCheckError):
        cm.lp_status(np.zeros(12), p)                     # a vector where a matrix is expected
    with pytest.raises(jaxtyping.TypeCheckError):
        cm.lp_status(np.array([[0] * 8] * 12), p)       # integers where floats are expected
    with pytest.raises(jaxtyping.TypeCheckError):
        cm.farkas_lp(A, p)                                # farkas_lp takes M transposed: (8, 12), not (12, 8)
    with pytest.raises(jaxtyping.TypeCheckError):
        cm.float_vector([[Fr(1)], [Fr(2)]])               # nested data cannot make a vector
    with pytest.raises(jaxtyping.TypeCheckError):
        cm.float_matrix([Fr(1), Fr(2)])                   # flat data cannot make a matrix


# ---- Pint units on check_mediation_example ------------------------------------------------------------

def test_mediation_declared_units_pass(fresh: None) -> None:
    med = load("check_mediation_example")
    Q = med.UREG.Quantity
    assert med.exact(Q(Fr(1, 4), "score_point / hour"), med.POINT_PER_HOUR) == Fr(1, 4)
    assert [med.exact(t, med.SCORE_POINT) for t in med.THRESHOLDS] == [Fr(0), Fr(1, 2), Fr(1), Fr(2)]
    res = med.analyse(Fr(1), Fr(1, 4), "H1", report=False, unit=med.POINT_PER_HOUR)
    assert res is not None and res[1] == (Fr(89, 80), Fr(273, 80))


def test_mediation_wrong_units_raise(fresh: None) -> None:
    med = load("check_mediation_example")
    Q = med.UREG.Quantity
    with pytest.raises(pint.DimensionalityError):
        med.exact(Fr(1), med.POINT_PER_HOUR)                                  # a bare number
    with pytest.raises(pint.DimensionalityError):
        med.exact(Q(Fr(1, 60), "score_point / minute"), med.POINT_PER_HOUR)   # minutes where hours are expected
    with pytest.raises(pint.DimensionalityError):
        med.exact(Q(3, "hour"), med.SCORE_POINT)                              # hours where score points are expected
    with pytest.raises(pint.DimensionalityError):
        med.exact(Q(Fr(1), "point"), med.SCORE_POINT)                         # Pint's "point" is a length
    with pytest.raises(TypeError):
        med.exact(Q(0.25, "score_point / hour"), med.POINT_PER_HOUR)          # a float magnitude is not exact
    for unit in ("score_point / minute", "score_point", "dimensionless"):
        with pytest.raises(pint.DimensionalityError):
            med.analyse(Fr(1), Fr(1, 4), "H1", report=False, unit=med.UREG.Unit(unit))
