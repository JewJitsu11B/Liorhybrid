"""Shape checks (jaxtyping + beartype) on python/check_posters.py.

check_posters annotates its numpy arrays with jaxtyping shapes: clifford_check takes a list of square
integer matrices (`Int[I64, "N N"]`) and same() compares two arrays of any shape. Those annotations are
inert when the script runs; here the module is imported through jaxtyping's import hook with beartype, so
every annotated function checks what it is called with. A non-square matrix or a float matrix passed as a
Clifford generator must raise, real generators must pass, and same() must keep np.array_equal's meaning
(arrays of different shapes compare unequal, they do not raise).

The hook decorates every function and method of the module, so importing it already runs the module-level
root-system code under beartype, and test_hooked_main_is_byte_identical runs the whole script that way: its
output must equal the recorded baseline byte for byte, which checks that the annotations hold at run time.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_shapes_posters.py -q
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import beartype
import jaxtyping
import numpy as np
import pytest
import sympy

# as in conftest.py (not imported: the type checkers do not put tests/ on the import path)
REPO = Path(__file__).resolve().parent.parent
PY_SRC = Path(os.environ.get("CUSTODES_PY_SRC", REPO / "python")).resolve()
MODULE = "check_posters"
BASELINE = json.loads((Path(__file__).parent / "baseline_counts.json").read_text())["scripts"][MODULE + ".py"]


def gil_enabled() -> bool:
    if sys.version_info >= (3, 13):
        return sys._is_gil_enabled()
    return True   # interpreters before 3.13 always run with the GIL


@pytest.fixture(scope="module")
def hooked_module() -> Iterator[ModuleType]:
    """Import the script from PY_SRC once through the hook (no bytecode written) and forget it after.

    Once per test module, not per test: beartype caches the classes named in annotations (RootSystem) by
    module name, so a second hooked import of the same module would be checked against the first import's
    classes and fail at random (only when its O(1) sampling happens to look at such a value)."""
    mp = pytest.MonkeyPatch()
    mp.setenv("CUSTODES_TARGET_ROOT", str(REPO))
    mp.setattr(sys, "path", [str(PY_SRC), *sys.path])
    mp.setattr(sys, "dont_write_bytecode", True)
    importlib.invalidate_caches()
    sys.modules.pop(MODULE, None)
    # The script is imported by name at run time, so its attributes are Any to the type checkers. That is
    # deliberate: the negative cases pass wrong shapes on purpose, which a typed call would (rightly)
    # refuse statically; here the run-time checks are under test.
    with jaxtyping.install_import_hook(MODULE, "beartype.beartype"):
        module = importlib.import_module(MODULE)
    yield module
    sys.modules.pop(MODULE, None)
    mp.undo()


@pytest.fixture
def cp(hooked_module: ModuleType) -> ModuleType:
    """The hooked script with its PASS/FAIL counters reset."""
    assert not gil_enabled(), f"importing {MODULE} under the hook re-enabled the GIL"
    for counter in ("npass", "nfail"):
        setattr(hooked_module, counter, 0)
    return hooked_module


def ints(rows: list[list[int]]) -> np.ndarray[tuple[int, ...], np.dtype[np.int64]]:
    return np.array(rows, dtype=np.int64)


def test_gil_stays_off(cp: ModuleType) -> None:
    assert (jaxtyping.__name__, beartype.__name__, sympy.__name__) == ("jaxtyping", "beartype", "sympy")
    assert not gil_enabled(), "importing jaxtyping, beartype, numpy or sympy re-enabled the GIL"
    assert cp.__name__ == MODULE
    assert not gil_enabled()


def test_right_shapes_pass(cp: ModuleType) -> None:
    X, Z = ints([[0, 1], [1, 0]]), ints([[1, 0], [0, -1]])
    cp.clifford_check("Cl(2,0) = M2(R)", [X, Z], [1, 1], 2)            # squares, anticommute, 4 monomials span
    E = ints([[0, 1], [-1, 0]])
    cp.clifford_check("Cl(0,1) in M2(R)", [E], [-1], 2)
    assert (cp.npass, cp.nfail) == (5, 1)         # Cl(0,1): 2 monomials cannot span M2(R), an honest FAIL
    assert cp.same(X, X) and not cp.same(X, Z)
    assert not cp.same(X, ints([[0, 1, 0], [1, 0, 0]]))    # different shapes: unequal, as np.array_equal


def test_wrong_shapes_raise(cp: ModuleType) -> None:
    with pytest.raises(jaxtyping.TypeCheckError):
        cp.clifford_check("non-square", [ints([[0, 1, 0], [1, 0, 0]])], [1], 2)
    with pytest.raises(jaxtyping.TypeCheckError):
        cp.clifford_check("a vector", [np.array([0, 1], dtype=np.int64)], [1], 2)
    with pytest.raises(jaxtyping.TypeCheckError):
        cp.clifford_check("floats", [np.eye(2)], [1], 2)                 # Int expected, float64 given
    with pytest.raises(jaxtyping.TypeCheckError):
        cp.same([[1]], ints([[1]]))                                       # not an array
    assert (cp.npass, cp.nfail) == (0, 0), "a refused call must not have counted any check"


def test_hooked_main_is_byte_identical(cp: ModuleType, capfd: pytest.CaptureFixture[str]) -> None:
    capfd.readouterr()
    with pytest.raises(SystemExit) as exc:
        cp.main()
    out, err = capfd.readouterr()
    assert exc.value.code == BASELINE["returncode"]
    assert hashlib.sha256(out.encode()).hexdigest() == BASELINE["stdout_sha256"], out[-400:]
    assert err == ""
    assert not gil_enabled()
