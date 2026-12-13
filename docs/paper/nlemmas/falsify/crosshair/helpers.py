"""Typed access to the check-script helpers analysed by the CrossHair contracts (nothing is copied).

Scripts whose checks run only when executed as the main program (falsify/z3/*.py, falsify/hypothesis/nl_core.py) are imported.
Unguarded scripts (oy/oy_check.py, defs/agents_check.py, category/check_category.py) run their whole check and
raise SystemExit when imported, so from those only the named top-level definitions are taken: the file is parsed
and its import statements, the named type aliases and the named `def`s are compiled from the file itself and
executed in a fresh namespace (no other top-level statement runs).

Every helper is handed out with a static type only after its run-time annotations have been compared with the
expected ones (`_matches`), so the TypeGuards below are checked narrowings, not casts.
Importing this module prints nothing and leaves the global `random` state unchanged; IMPORT_STDOUT and
IMPORT_RANDOM_OK record that (run_crosshair.py checks both in a plain interpreter: under beartype the type checks
themselves draw from the global random stream, so IMPORT_RANDOM_OK is only meaningful there).
"""
from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import io
import os
import random
import sys
import typing
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import TypeGuard

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # docs/paper/nlemmas
for _d in (os.path.join(ROOT, "falsify", "z3"), os.path.join(ROOT, "falsify", "hypothesis")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

Delib = tuple[frozenset[int], frozenset[int], bool]
State = tuple[int, ...]
Regime = tuple[int, int]
SigmaT = tuple[frozenset[int], ...]
Ring = tuple[int, ...]

IsNLemmaPy = Callable[[list[set[int]], int], bool]
IsNLemmaCore = Callable[[SigmaT, int], bool]
IsNLemmaOf = Callable[[int, SigmaT, int], bool]
FamilyCore = Callable[[SigmaT, int], frozenset[frozenset[int]]]
MinyanWitness = Callable[[list[int], int], bool]
Crit = Callable[[int], bool]
StepOptions = Callable[[frozenset[int], frozenset[int], bool], list[Delib]]
PySigma = Callable[[list[list[int]], int], set[str]]
WeakestLink = Callable[[int, int], int]
PyMinimal = Callable[[tuple[int, ...], list[tuple[int, ...]]], bool]
Pacc216b = Callable[[list[Fraction], int], list[bool]]
PyFarkas = Callable[[list[list[Fraction]], list[list[Fraction]], list[Fraction]], bool]
AgentsFamily = Callable[[Sequence[Ring], Sequence[int], Callable[[Ring], set[int]]], set[frozenset[int]]]
AgentsIsNLemma = Callable[[Sequence[Ring], Sequence[int], Callable[[Ring], set[int]]], bool]
Spec = Callable[[Regime, State, State], bool]


def _hints(f: object) -> dict[str, str]:
    """Run-time annotations of f (aliases resolved in f's module), as `inspect.formatannotation` strings."""
    if not callable(f):
        return {}
    hints: dict[str, object] = typing.get_type_hints(f)
    return {k: inspect.formatannotation(v) for k, v in hints.items()}


def _matches(f: object, expected: dict[str, str]) -> bool:
    return callable(f) and _hints(f) == expected


def is_py_is_nlemma(f: object) -> TypeGuard[IsNLemmaPy]:
    return _matches(f, {"sig": "list[set[int]]", "k": "int", "return": "bool"})


def is_core_is_nlemma(f: object) -> TypeGuard[IsNLemmaCore]:
    return _matches(f, {"sigma": "tuple[frozenset[int], ...]", "n": "int", "return": "bool"})


def is_core_is_nlemma_of(f: object) -> TypeGuard[IsNLemmaOf]:
    return _matches(f, {"m": "int", "sigma": "tuple[frozenset[int], ...]", "n": "int", "return": "bool"})


def is_core_family(f: object) -> TypeGuard[FamilyCore]:
    return _matches(f, {"sigma": "tuple[frozenset[int], ...]", "n": "int", "return": "frozenset[frozenset[int]]"})


def is_minyan_witness(f: object) -> TypeGuard[MinyanWitness]:
    return _matches(f, {"sel": "list[int]", "k": "int", "return": "bool"})


def is_crit(f: object) -> TypeGuard[Crit]:
    return _matches(f, {"k": "int", "return": "bool"})


def is_step_options(f: object) -> TypeGuard[StepOptions]:
    return _matches(f, {"obj": "frozenset[int]", "res": "frozenset[int]", "con": "bool",
                        "return": "list[tuple[frozenset[int], frozenset[int], bool]]"})


def is_py_sigma(f: object) -> TypeGuard[PySigma]:
    return _matches(f, {"u": "list[list[int]]", "x": "int", "return": "set[str]"})


def is_wl(f: object) -> TypeGuard[WeakestLink]:
    return _matches(f, {"a": "int", "b": "int", "return": "int"})


def is_py_minimal(f: object) -> TypeGuard[PyMinimal]:
    return _matches(f, {"G": "tuple[int, ...]", "seq": "list[tuple[int, ...]]", "return": "bool"})


def is_pacc216b(f: object) -> TypeGuard[Pacc216b]:
    return _matches(f, {"X": "list[fractions.Fraction]", "n": "int", "return": "list[bool]"})


def is_py_farkas(f: object) -> TypeGuard[PyFarkas]:
    return _matches(f, {"P": "list[list[fractions.Fraction]]", "Y": "list[list[fractions.Fraction]]",
                        "Z": "list[fractions.Fraction]", "return": "bool"})


def is_agents_family(f: object) -> TypeGuard[AgentsFamily]:
    return _matches(f, {"X": "collections.abc.Sequence[~T]", "K": "collections.abc.Sequence[int]",
                        "sigma": "collections.abc.Callable[[~T], set[int]]", "return": "set[frozenset[int]]"})


def is_agents_is_nlemma(f: object) -> TypeGuard[AgentsIsNLemma]:
    return _matches(f, {"X": "collections.abc.Sequence[~T]", "K": "collections.abc.Sequence[int]",
                        "sigma": "collections.abc.Callable[[~T], set[int]]", "return": "bool"})


def is_spec(f: object) -> TypeGuard[Spec]:
    return _matches(f, {"r": "tuple[int, int]", "x": "tuple[int, ...]", "y": "tuple[int, ...]", "return": "bool"})


def imported(module: str, name: str) -> object:
    """Attribute `name` of an imported (guarded) check script."""
    mod = importlib.import_module(module)
    found: object = vars(mod)[name]
    return found


def load_defs(relpath: str, names: Sequence[str]) -> dict[str, object]:
    """Compile and run only the imports, the named aliases and the named defs of an unguarded script."""
    path = os.path.join(ROOT, relpath)
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    keep: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            keep.append(node)
    defined = {n.name for n in keep if isinstance(n, ast.FunctionDef)} | {
        t.id for n in keep if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    missing = set(names) - defined
    if missing:
        raise LookupError(f"{relpath}: no top-level definition of {sorted(missing)}")
    ns: dict[str, object] = {"__name__": "srcload_" + os.path.splitext(os.path.basename(path))[0]}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    return ns


class HelperTypeError(TypeError):
    pass


_rs0 = random.getstate()
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    _f1 = imported("nlemma_z3", "py_is_nlemma")
    _f2 = imported("nl_core", "is_nlemma")
    _f3 = imported("nl_core", "is_nlemma_of")
    _f4 = imported("nl_core", "family")
    _f5 = imported("oy_z3", "py_minyan_witness")
    _f6 = imported("games_z3", "py_sigma")
    _f7 = imported("games_z3", "wl")
    _f8 = imported("appc_z3", "py_minimal")
    _f9 = imported("helly_z3", "pacc216b")
    _f10 = imported("helly_z3", "py_farkas")
    _oy = load_defs("oy/oy_check.py", ["Delib", "crit", "step_options"])
    _ag = load_defs("defs/agents_check.py", ["T", "family", "is_nlemma"])
    _cat = load_defs("category/check_category.py", ["State", "Regime", "s3", "spec"])
IMPORT_STDOUT: str = _buf.getvalue()
IMPORT_RANDOM_OK: bool = random.getstate() == _rs0


def _pick_py_is_nlemma() -> IsNLemmaPy:
    f = _f1
    if is_py_is_nlemma(f):
        return f
    raise HelperTypeError("nlemma_z3.py_is_nlemma")


def _pick_core_is_nlemma() -> IsNLemmaCore:
    f = _f2
    if is_core_is_nlemma(f):
        return f
    raise HelperTypeError("nl_core.is_nlemma")


def _pick_core_is_nlemma_of() -> IsNLemmaOf:
    f = _f3
    if is_core_is_nlemma_of(f):
        return f
    raise HelperTypeError("nl_core.is_nlemma_of")


def _pick_core_family() -> FamilyCore:
    f = _f4
    if is_core_family(f):
        return f
    raise HelperTypeError("nl_core.family")


def _pick_minyan_witness() -> MinyanWitness:
    f = _f5
    if is_minyan_witness(f):
        return f
    raise HelperTypeError("oy_z3.py_minyan_witness")


def _pick_py_sigma() -> PySigma:
    f = _f6
    if is_py_sigma(f):
        return f
    raise HelperTypeError("games_z3.py_sigma")


def _pick_wl() -> WeakestLink:
    f = _f7
    if is_wl(f):
        return f
    raise HelperTypeError("games_z3.wl")


def _pick_py_minimal() -> PyMinimal:
    f = _f8
    if is_py_minimal(f):
        return f
    raise HelperTypeError("appc_z3.py_minimal")


def _pick_pacc216b() -> Pacc216b:
    f = _f9
    if is_pacc216b(f):
        return f
    raise HelperTypeError("helly_z3.pacc216b")


def _pick_py_farkas() -> PyFarkas:
    f = _f10
    if is_py_farkas(f):
        return f
    raise HelperTypeError("helly_z3.py_farkas")


def _pick_crit() -> Crit:
    f = _oy["crit"]
    if is_crit(f):
        return f
    raise HelperTypeError("oy_check.crit")


def _pick_step_options() -> StepOptions:
    f = _oy["step_options"]
    if is_step_options(f):
        return f
    raise HelperTypeError("oy_check.step_options")


def _pick_agents_family() -> AgentsFamily:
    f = _ag["family"]
    if is_agents_family(f):
        return f
    raise HelperTypeError("agents_check.family")


def _pick_agents_is_nlemma() -> AgentsIsNLemma:
    f = _ag["is_nlemma"]
    if is_agents_is_nlemma(f):
        return f
    raise HelperTypeError("agents_check.is_nlemma")


def _pick_spec() -> Spec:
    f = _cat["spec"]
    if is_spec(f):
        return f
    raise HelperTypeError("check_category.spec")


py_is_nlemma: IsNLemmaPy = _pick_py_is_nlemma()        # falsify/z3/nlemma_z3.py
core_is_nlemma: IsNLemmaCore = _pick_core_is_nlemma()  # falsify/hypothesis/nl_core.py
core_is_nlemma_of: IsNLemmaOf = _pick_core_is_nlemma_of()
core_family: FamilyCore = _pick_core_family()
py_minyan_witness: MinyanWitness = _pick_minyan_witness()  # falsify/z3/oy_z3.py
py_sigma: PySigma = _pick_py_sigma()                   # falsify/z3/games_z3.py
wl: WeakestLink = _pick_wl()
py_minimal: PyMinimal = _pick_py_minimal()             # falsify/z3/appc_z3.py
pacc216b: Pacc216b = _pick_pacc216b()                  # falsify/z3/helly_z3.py
py_farkas: PyFarkas = _pick_py_farkas()
crit: Crit = _pick_crit()                              # oy/oy_check.py (definitions only)
step_options: StepOptions = _pick_step_options()
agents_family: AgentsFamily = _pick_agents_family()    # defs/agents_check.py (definitions only)
agents_is_nlemma: AgentsIsNLemma = _pick_agents_is_nlemma()
category_spec: Spec = _pick_spec()                     # category/check_category.py (definitions only)
