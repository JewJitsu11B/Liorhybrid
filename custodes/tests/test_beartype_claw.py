"""beartype.claw is live over the project's own code during the test run (tests/conftest.py).

Each covered tree gets one real function called twice: with the type its annotation names (must pass and
return the usual value) and with a wrong type (must raise beartype's parameter violation, not a TypeError
from deeper inside). A Python subprocess started by the suite must be under the claw too, and the GIL must
stay off with beartype loaded. The shipped package must not import beartype (the same check G8 runs).

Planted fault: CUSTODES_BEARTYPE_CLAW=0 turns the claw off, and every test here except the GIL and shipped
package checks then fails (tools/beartype_step.py runs that and records it).

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_beartype_claw.py -q
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import pytest
from beartype.roar import BeartypeCallHintParamViolation

REPO = Path(__file__).resolve().parent.parent
PY_SRC = Path(os.environ.get("CUSTODES_PY_SRC", REPO / "python")).resolve()
sys.path.insert(0, str(REPO))   # gates.*, tools.* as namespace packages, as tests/test_scripts.py does
sys.path.insert(1, str(REPO / "python"))

from custodes_cert import schema  # noqa: E402
from gates import g6_python, g8_scope  # noqa: E402

LOADER = "BeartypeSourceFileLoader"   # beartype.claw loads every source module through this once it is on
MARKER = "__claw_state_beartype__"    # and injects this global only into the modules it transformed


def gil_enabled() -> bool:
    if sys.version_info >= (3, 13):
        return sys._is_gil_enabled()
    return True   # interpreters before 3.13 always run with the GIL


def untyped(f: Callable[..., object]) -> Callable[..., object]:
    """The function with its parameter types hidden from the static checkers: the wrong-typed calls below
    are deliberate, and only the run-time check is under test."""
    return f


def clawed(mod: ModuleType) -> bool:
    spec = mod.__spec__
    return spec is not None and type(spec.loader).__name__ == LOADER and MARKER in vars(mod)


@pytest.fixture
def kan_bounds() -> Iterator[ModuleType]:
    """python/check_kan_bounds.py imported by name (as the claw sees a script), forgotten afterwards."""
    mp = pytest.MonkeyPatch()
    mp.setattr(sys, "path", [str(PY_SRC), *sys.path])
    mp.setattr(sys, "dont_write_bytecode", True)
    mp.setenv("CUSTODES_TARGET_ROOT", str(REPO))
    sys.modules.pop("check_kan_bounds", None)
    yield importlib.import_module("check_kan_bounds")
    sys.modules.pop("check_kan_bounds", None)
    mp.undo()


def test_project_modules_transformed_by_the_claw() -> None:
    for mod in (schema, g6_python, g8_scope):
        assert clawed(mod), f"{mod.__name__} was not transformed by beartype.claw"
    assert not clawed(importlib.import_module("fractions")), "the claw reached beyond the project's code"


def test_custodes_cert_wrong_type_raises() -> None:
    enc_q = untyped(schema.enc_q)
    assert enc_q(Fraction(3, 4)) == schema.enc_q(Fraction(3, 4))
    with pytest.raises(BeartypeCallHintParamViolation):
        enc_q("3/4")


def test_gates_wrong_type_raises() -> None:
    parse = untyped(g6_python.parse_summary)
    assert parse("PASS=3 FAIL=0\n") == g6_python.parse_summary("PASS=3 FAIL=0\n")
    with pytest.raises(BeartypeCallHintParamViolation):
        parse(b"PASS=3 FAIL=0\n")


def test_tools_wrong_type_raises() -> None:
    mod = importlib.import_module("tools.typecheck_step")
    assert clawed(mod)
    glob_re = untyped(getattr(mod, "glob_re"))
    assert glob_re("python/*.py") is not None
    with pytest.raises(BeartypeCallHintParamViolation):
        glob_re(Path("python/*.py"))


def test_script_wrong_type_raises(kan_bounds: ModuleType) -> None:
    assert clawed(kan_bounds)
    add = untyped(getattr(kan_bounds, "add"))
    assert add(Fraction(1, 2), Fraction(1, 3)) == Fraction(5, 6)
    with pytest.raises(BeartypeCallHintParamViolation):
        add("1/2", Fraction(1, 3))


def test_subprocess_under_the_claw_gil_off() -> None:
    code = ("import sys, custodes_cert.schema as s; "
            f"print(type(s.__spec__.loader).__name__, {MARKER!r} in vars(s), sys._is_gil_enabled())")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, cwd=REPO)
    assert r.returncode == 0, r.stderr[-400:]
    assert r.stdout.split() == [LOADER, "True", "False"], f"subprocess: {r.stdout!r} {r.stderr[-400:]!r}"


def test_gil_off_with_beartype_active() -> None:
    import beartype
    assert beartype.__version__
    assert not gil_enabled(), "beartype (or a module it decorated) re-enabled the GIL"


def test_shipped_package_does_not_import_beartype() -> None:
    files = g8_scope.shipped_files(REPO)
    assert files, "pyproject.toml names no shipped package"
    hits = [p.relative_to(REPO).as_posix() for p in files if g8_scope.imports_beartype(p) is not False]
    assert hits == [], f"shipped files importing beartype (or unparsable): {hits}"
