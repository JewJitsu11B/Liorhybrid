"""The composed error bound and the four design rules (v0.1.9 step 9): python/custodes_cert/imaging_rules.py and
lean/Custodes/Imaging/Compose.lean.

The bound is computed here a second time, from the matrices of all stages, and every factor is reached by a row of samples
with a pattern of signs. No line of that is shared with the module. The checks take the module as an argument, so the same
checks run on weakened copies of it, and each copy must fail one.

The fast tests read the Lean module only as text; the lean_kernel tests at the end compile it. The readers of both pins are
those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there by path. A change of a
statement or a definition changes both pin files in the same commit. If only the hash in the last line of the text pin
differs, a proof changed: read the diff of the module before the new hash goes into the pin."""
from __future__ import annotations

import importlib.util
import random
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import MISSING, fields
from fractions import Fraction as F
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from custodes_cert import imaging_rules

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "python" / "custodes_cert" / "imaging_rules.py"
LEAN = ROOT / "lean" / "Custodes" / "Imaging" / "Compose.lean"
PINS = Path(__file__).resolve().parent / "fixtures" / "imaging_compose"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"
H = F(1, 2)
Plan = dict[str, Any]


# ------------------------------------------------------------------------------------------- plans

def stencil(name: str, *kernel: F | int, factor: F | int | None, **more: Any) -> Plan:
    return {"name": name, "kind": "stencil", "kernel": kernel, "border": "ring", "clamp": False, "factor": factor,
            "e": F(0), "e_source": "declared", **more}


ROUND: Plan = {"rounded": True, "e": H, "e_source": "proved"}
EXACT: Plan = {"rounded": False, "e": F(0)}
DECODE: Plan = {"name": "decode", "kind": "other", "factor": F(1), "e": F(1), "e_source": "measured"}
SHARPEN = stencil("sharpen", -H, 2, -H, factor=3, **ROUND)
BLUR = stencil("blur", F(1, 4), H, F(1, 4), factor=1, **ROUND)
SHIFT = stencil("shift by 1/2", 1, factor=1, **ROUND)
HALVE: Plan = {"name": "halve", "kind": "blocks", "factor": F(1), **ROUND}
JPEG: Plan = {"name": "encode", "kind": "other", "factor": F(1), "encode": "lossy", "e": F(3), "e_source": "measured"}
TABLE: Plan = {"name": "gamma", "kind": "table", "table": (0, 2, 5, 9), "factor": F(4), "e": H, "e_source": "declared"}
CLAMPED = [{**DECODE}, {**BLUR, **EXACT, "clamp": True}, {**SHARPEN, **EXACT}]
EDGES = [stencil("first", -1, -1, 1, factor=3, border="edge"), stencil("second", -1, -1, -1, factor=3, border="edge")]


def chain(mod: ModuleType, stages: list[Plan], **more: Any) -> Any:
    return mod.Chain(**{"d0": F(0), "width": 8, "stages": tuple(mod.Stage(**s) for s in stages), **more})


def without(plan: Plan, *words: str) -> Plan:
    assert set(words) <= set(plan)
    return {k: v for k, v in plan.items() if k not in words}


def in_memory(src: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The module from a source text, without the type checks that the test run adds to the package. No file is written."""
    copy = ModuleType("copy_of_imaging_rules")
    monkeypatch.setitem(sys.modules, copy.__name__, copy)
    exec(compile(src, copy.__name__, "exec"), copy.__dict__)
    return copy


def refused(call: Callable[[], object]) -> str:
    """The reason and the text of the refusal, or nothing."""
    try:
        call()
    except ValueError as e:
        return str(e) if str(e).startswith(f"{getattr(e, 'reason', None)}: ") else f"no reason: {e}"
    return ""


# (label, stages, what the chain states, the rule, the stage or None for the whole chain, the reason, a number in the text)
FAULTS: list[tuple[str, list[Plan], Plan, int, int | None, str, str]] = [
    ("three rounded shifts", [SHIFT] * 3, {}, 1, None, "rounded_more_than_once", "3 stages"),
    ("three rounded shifts, bound 1/2", [SHIFT] * 3, {"bound": H}, 1, None, "bound_understated", "needed 3/2"),
    ("chained levels", [HALVE] * 3, {"level_source": "previous_level"}, 2, None, "chained_level_without_bound", ""),
    ("chained levels, bound 1", [HALVE] * 3, {"level_source": "previous_level", "bound": F(1)}, 2, None, "bound_understated", "needed 3/2"),
    ("chained level, rounded once", [{**HALVE, **EXACT}, HALVE], {"level_source": "previous_level"}, 2, None, "chained_level_without_bound", ""),
    ("two lossy stages", [JPEG, JPEG], {}, 3, None, "second_lossy_encode", "2 stages"),
    ("two lossy stages, bound 5", [JPEG, JPEG], {"bound": F(5)}, 3, None, "bound_understated", "needed 6"),
    ("a lossy stage without e", [JPEG, {**JPEG, "e": None}], {"bound": F(9)}, 3, 1, "own_error_missing", "stage 1"),
    ("one lossy stage without e", [{**JPEG, "e": None}], {}, 3, 0, "own_error_missing", "stage 0"),
    ("a bound beside a stage without e", [{**BLUR, **EXACT, "e": None}], {"bound": F(9)}, 1, 0, "own_error_missing", "stage 0"),
    ("sharpen without factor", [DECODE, {**SHARPEN, "factor": None}], {}, 4, 1, "factor_missing", "stage 1"),
    ("other stage without factor", [{**DECODE, "factor": None}], {"bound": F(9)}, 4, 0, "factor_missing", "stage 0"),
    ("sharpen with factor 1", [DECODE, {**SHARPEN, "factor": F(1)}], {}, 4, 1, "factor_understated", "computed 3"),
    ("table with factor 3", [{**TABLE, "factor": F(3)}], {}, 4, 0, "factor_understated", "computed 4"),
    ("falling table with factor 3", [{**TABLE, "table": (9, 5, 2, 0), "factor": F(3)}], {}, 4, 0, "factor_understated", "computed 4"),
    ("blocks with factor 1/2", [{**HALVE, "factor": H}], {}, 4, 0, "factor_understated", "computed 1"),
    ("rounded with declared e 49/100", [{**SHIFT, "e": F(49, 100), "e_source": "declared"}], {}, 1, 0, "rounding_error_understated", "stated 49/100"),
    ("rounded with proved e 0", [{**SHIFT, "e": F(0)}], {}, 1, 0, "rounding_error_understated", "stated 0"),
    ("rounded, source not stated", [{**SHIFT, "e": F(0), "e_source": None}], {}, 1, 0, "rounding_error_understated", "stated 0"),
    ("two rounded shifts", [SHIFT] * 2, {}, 1, None, "rounded_more_than_once", "2 stages"),
    ("two stages that round and lose, bound 1/2", [{**JPEG, **ROUND}] * 2, {"bound": H}, 1, None, "bound_understated", "needed 1"),
    ("understated though rounded once", [DECODE, {**SHARPEN, **EXACT}, BLUR], {"bound": F(1)}, 1, None, "bound_understated", "needed 2"),
]
MAIN = [DECODE, SHARPEN, BLUR]
GENUINE: list[tuple[str, list[Plan], Plan]] = [
    ("main chain, bound 5/2", MAIN, {"bound": F(5, 2)}),
    ("main chain, bound 4", MAIN, {"bound": F(4)}),
    ("rounded once, no bound", [DECODE, {**SHARPEN, **EXACT}, BLUR], {}),
    ("one lossy stage, measured", [JPEG], {}),
    ("level 3 from the previous one, bound 3/2", [HALVE] * 3, {"level_source": "previous_level", "bound": F(3, 2)}),
    ("level from level 0", [HALVE], {"level_source": "base"}),
    ("table with factor 4", [TABLE], {}),
    ("larger factor", [{**SHARPEN, "factor": F(7, 2)}], {}),
    ("rounded, measured below 1/2", [{**HALVE, "e": F(1, 8), "e_source": "measured"}], {}),
    ("own error not stated, no loss and no bound", [{**DECODE, "e": None}, {**SHIFT, "e": None}], {}),
    ("lossless twice", [{**JPEG, "encode": "lossless", "e": F(0)}] * 2, {}),
]
# (label, stages, what the chain states, a wrong value, the computed one)
MISMATCHES: list[tuple[str, list[Plan], Plan, F, F]] = [
    ("sharpen and blur swapped", [DECODE, BLUR, SHARPEN], {}, F(5, 2), F(7, 2)),
    ("clamp between", CLAMPED, {}, F(3, 2), F(3)),
    ("clamp not stated", [CLAMPED[0], {**CLAMPED[1], "clamp": None}, CLAMPED[2]], {}, F(3, 2), F(3)),
    ("kernel norm with a repeated border", EDGES, {"d0": F(1), "width": 9}, F(5), F(7)),
    ("border not stated", [DECODE, {**SHARPEN, "border": None}, {**BLUR, "border": None}], {}, F(5, 2), F(4)),
    ("border not stated, one sample", [{**SHARPEN, **EXACT, "border": None}], {"d0": F(1), "width": 1}, F(1), F(3)),
    ("row length not stated", MAIN, {"width": None}, F(5, 2), F(4)),
    ("more than the bound", MAIN, {}, F(4), F(5, 2)),
]
QUIET = [{**BLUR, **EXACT}, {**SHARPEN, **EXACT}]
# (label, stages, what the chain states, the composed bound or the reason why there is none, the broken rules). Here a word
# is not in the plan at all. With the word stated the first three have the bound 3/2.
LEFT_OUT: list[tuple[str, list[Plan], Plan, F | str, list[str]]] = [
    ("clamp", [without(s, "clamp") for s in QUIET], {"d0": F(1), "width": 8}, F(3), []),
    ("border", [without(s, "border") for s in QUIET], {"d0": F(1), "width": 8}, F(3), []),
    ("width", QUIET, {"d0": F(1)}, F(3), []),
    ("e of a lossy stage", [without(JPEG, "e")], {"d0": F(0)}, "own_error_missing", ["own_error_missing"]),
    ("e of another stage", [without(DECODE, "e")], {"d0": F(0)}, "own_error_missing", []),
    ("factor", [without(DECODE, "factor")], {"d0": F(1)}, "factor_missing", ["factor_missing"]),
    ("e_source", [without({**SHIFT, "e": F(0)}, "e_source")], {"d0": F(0)}, F(0), ["rounding_error_understated"]),
]
# Stages that are no stencil state a border and no clamp as well; that does not bring them into a run. (label, stages, bound)
OPEN: Plan = {"border": "ring", "clamp": False, "e": F(0)}
G, O, B = {**TABLE, **OPEN}, {**DECODE, **OPEN, "factor": F(2)}, {**HALVE, **EXACT, **OPEN}
NO_RUN: list[tuple[str, list[Plan], F]] = [
    ("two tables", [G, G], F(16)), ("table, sharpen", [G, QUIET[1]], F(12)), ("sharpen, table", [QUIET[1], G], F(12)),
    ("two others", [O, O], F(4)), ("other, sharpen", [O, QUIET[1]], F(6)), ("sharpen, other", [QUIET[1], O], F(6)),
    ("blocks, sharpen", [B, QUIET[1]], F(3)), ("sharpen, blocks", [QUIET[1], B], F(3)),
    ("a table with one entry and the own error 1", [{**TABLE, "table": (3,), "factor": F(0), "e": F(1)}], F(1)),
]


def the_faults(mod: ModuleType) -> None:
    for label, stages, more, rule, stage, reason, number in FAULTS:
        found = mod.violations(chain(mod, stages, **more))
        assert [(v.rule, v.stage, v.reason) for v in found] == [(rule, stage, reason)], (label, found)
        assert re.search(rf"{number}(?![\d/])", found[0].text), (label, found)


def the_genuine_plans(mod: ModuleType) -> None:
    for label, stages, more in GENUINE:
        assert mod.violations(chain(mod, stages, **more)) == [], label


def the_stated_values(mod: ModuleType) -> None:
    for label, stages, more, wrong, true in MISMATCHES:
        c = chain(mod, stages, **more)
        assert refused(lambda: mod.check_composed(c, wrong)) == f"composed_bound_mismatch: stated {wrong}, computed {true}", label
        assert mod.composed_bound(c) == true and refused(lambda: mod.check_composed(c, true)) == "", label


def the_words_left_out(mod: ModuleType) -> None:
    """What a plan leaves out is read as the worse case, or is refused by name."""
    for label, stages, more, want, rules in LEFT_OUT:
        c = mod.Chain(stages=tuple(mod.Stage(**s) for s in stages), **more)
        assert [v.reason for v in mod.violations(c)] == rules, label
        if isinstance(want, F):
            assert mod.composed_bound(c) == want, label
            assert refused(lambda: mod.check_composed(c, F(3, 2))) == f"composed_bound_mismatch: stated 3/2, computed {want}", label
        else:
            assert refused(lambda: mod.composed_bound(c)).split(":")[0] == want, label
    stated = [{f.name: f.default for f in fields(t) if f.default is not MISSING} for t in (mod.Stage, mod.Chain)]
    assert stated == [{"kernel": None, "border": None, "axis": "x", "table": None, "factor": None, "clamp": None, "rounded": False,
                       "encode": "none", "e": None, "e_source": None}, {"width": None, "level_source": None, "bound": None}]


def the_kinds(mod: ModuleType) -> None:
    for label, stages, want in NO_RUN:
        assert mod.composed_bound(chain(mod, stages, d0=F(1))) == want, label
    assert refused(lambda: mod.Stage(name="s", kind="gauss", factor=F(1), e=F(0))).startswith("no reason: kind: 'gauss' is not one of ")


def the_plans_stay_as_they_are(mod: ModuleType) -> None:
    """A stage, a chain and a violation cannot be changed after they were read."""
    c = chain(mod, [{**JPEG, "factor": None}])
    for thing, word in ((c, "width"), (c.stages[0], "clamp"), (mod.violations(c)[0], "reason")):
        try:
            setattr(thing, word, None)
        except AttributeError:
            continue
        raise AssertionError(f"{type(thing).__name__}.{word} was changed")


# ------------------------------------------------------------------------------------------- the same numbers another way

Rows = list[list[F]]


def matrix(kernel: tuple[F, ...], n: int, border: str) -> Rows:
    m = [[F(0)] * n for _ in range(n)]
    for p in range(n):
        for j, w in enumerate(kernel):
            q = p + j - len(kernel) // 2
            while border == "ring" and not 0 <= q < n:
                q += n if q < 0 else -n
            m[p][sorted((0, q, n - 1))[1]] += w
    return m


def product(a: Rows, b: Rows) -> Rows:
    return [[sum((x * y for x, y in zip(r, c)), F(0)) for c in zip(*b)] for r in a]


def reached(maps: list[Rows]) -> F:
    """The factor of the maps, first to last: a row of signs is sent through them and arrives with this size."""
    m = maps[0]
    for a in maps[1:]:
        m = product(a, m)
    p = max(range(len(m)), key=lambda i: sum(abs(x) for x in m[i]))
    v = [F(1 if x >= 0 else -1) for x in m[p]]
    for a in maps:                                                  # sent through the stages one by one
        v = [sum((x * y for x, y in zip(r, v)), F(0)) for r in a]
    assert max(map(abs, v)) == v[p]
    return v[p]


def factor_again(stages: list[Plan], start: int, width: int | None) -> F:
    out, group = F(1), list[Plan]()

    def close() -> None:
        nonlocal out
        if group:
            lengths = [width or 40] if group[0]["at"] == "stated" else range(1, (width or 40) + 1) if group[0]["at"] == "shorter" else range(1, 16)
            out *= max(reached([matrix(g["kernel"], n, g["border"]) for g in group]) for n in lengths)
            group.clear()

    shorter = any(s["kind"] == "blocks" for s in stages[:start])
    for s in stages[start:]:
        if s["kind"] != "stencil" or s["border"] is None or width is None:
            close()
            if s["kind"] == "stencil":
                weights: tuple[F, ...] = s["kernel"]
                out *= sum((abs(w) for w in weights), F(0))
            elif s["kind"] == "table":
                out *= max(max(a - b, b - a) for a, b in zip(s["table"], s["table"][1:]))
            elif s["kind"] == "other":
                out *= s["factor"]
            shorter |= s["kind"] == "blocks"
            continue
        if group and (group[-1]["clamp"] is not False or (group[-1]["border"], group[-1]["axis"]) != (s["border"], s["axis"])):
            close()
        group.append({**s, "at": "any" if s["axis"] == "y" else "shorter" if shorter else "stated"})
    close()
    return out


def bound_again(c: Plan) -> F:
    s = c["stages"]
    return F(c["d0"] * factor_again(s, 0, c["width"]) + sum(x["e"] * factor_again(s, i + 1, c["width"]) for i, x in enumerate(s)))


def random_chain(rng: random.Random) -> Plan:
    stages: list[Plan] = []
    border, axis = rng.choice(["ring", "edge", "edge"]), rng.choice("xxxy")
    for i in range(rng.randint(1, 5)):
        s: Plan = {"name": f"s{i}", "kind": rng.choice(["stencil"] * 12 + ["blocks", "table", "other"]), "e": F(rng.randint(0, 6), rng.randint(1, 3))}
        if s["kind"] == "stencil":
            s |= {"kernel": tuple(F(rng.randint(-3, 3), rng.choice((1, 1, 2))) for _ in range(rng.choice((1, 2, 3, 3, 3, 3, 5)))),
                  "border": rng.choice([border] * 18 + ["ring", None]), "axis": rng.choice([axis] * 9 + ["x"]),
                  "clamp": rng.choice([False] * 10 + [True, None])}
        elif s["kind"] == "table":
            s["table"] = tuple(F(rng.randint(0, 9)) for _ in range(5))
        elif s["kind"] == "other":
            s["factor"] = F(rng.randint(0, 5), 2)
        stages.append(s)
    return {"d0": F(rng.randint(0, 4), 3), "stages": stages, "width": rng.choice([1, 2, 3, 4, 5, 7, 9, 12, None])}


def the_random_chains(mod: ModuleType) -> None:
    rng = random.Random(20261223)
    composed = 0
    for i in range(200):
        c = random_chain(rng)
        now = mod.composed_bound(chain(mod, c["stages"], d0=c["d0"], width=c["width"]))
        assert now == bound_again(c), (i, c)
        product_of_all = F(c["d0"])
        for s in c["stages"]:
            alone = bound_again({"d0": F(1), "stages": [{**s, "border": None, "e": F(0)} if "kernel" in s else {**s, "e": F(0)}], "width": None})
            product_of_all = product_of_all * alone + s["e"]
        assert now <= product_of_all, (i, c)
        composed += now < product_of_all
    assert composed > 50                                            # not only chains where composing changes nothing


def the_lengths(mod: ModuleType) -> None:
    """A repeated border: three stencils have the factor 20 on two samples and 16 on long rows."""
    three = [stencil(n, *k, factor=9, border="edge") for n, k in (("a", (0, 1, -1)), ("b", (-1, -2, -1)), ("c", (1, 2, -1, 2)))]
    column = [{**s, "axis": "y"} for s in three]
    halved = [{**HALVE, **EXACT}, *three]
    for want, stages, width in ((20, three, 2), (16, three, 3), (16, three, 12), (0, three, 1),
                                (20, halved, 12), (20, halved, 2), (0, halved, 1), (20, column, 1), (20, column, 12)):
        assert mod.composed_bound(chain(mod, stages, d0=F(1), width=width)) == want, (width, stages)
        assert bound_again({"d0": F(1), "stages": [{"axis": "x", **s} for s in stages], "width": width}) == want


def the_numbers_of_the_lean_statements(mod: ModuleType) -> None:
    """The numbers are read from the pinned statements, so both sides have to change together."""
    pin = {m[1]: x for x in SOURCE_PIN.read_text(encoding="utf-8").splitlines() if (m := re.search(r"\b(?:theorem|def) (\w+)", x))}

    def number(name: str, before: str) -> F:
        """The last number behind this sign: the one of the conclusion."""
        n, d = re.findall(before + r" (\d+)(?: / (\d+))?", pin[name])[-1]
        return F(int(n), int(d or 1))

    def error(stages: list[Plan], d0: F = F(0)) -> F:
        return F(mod.composed_bound(chain(mod, stages, d0=d0)))

    quiet = [{**SHARPEN, **EXACT}, {**BLUR, **EXACT}]
    assert error(MAIN) == number("composed_instance", "≤") == number("composed_instance_attained", "=") == F(5, 2)
    assert error(quiet, F(1)) == number("blur_sharpen_dist_le", "≤") == F(3, 2)
    assert error(quiet[::-1], F(1)) == number("sharpen_blur_dist_le", "≤") == F(3, 2)
    assert F(3, 2) < number("clamp_breaks_composition", "=") == 2 <= error(CLAMPED) == 3
    for name, true in (("table_instance", True), ("table_factor_refused", False)):
        m = re.search(r"checkTable \[([\d, ]+)\] (\d+) = (\w+)", pin[name])
        assert m is not None and (m[3] == "true") is true
        plan = {**TABLE, "table": tuple(F(x) for x in m[1].split(", ")), "factor": F(m[2])}
        assert (mod.violations(chain(mod, [plan])) == []) is true
    assert pin["drift_of_repeated_rounding"].endswith("= n / 2")
    assert [error([SHIFT] * n) for n in range(1, 7)] == [F(n, 2) for n in range(1, 7)]


CHECKS: list[Callable[[ModuleType], None]] = [the_faults, the_genuine_plans, the_stated_values, the_words_left_out, the_kinds,
                                              the_plans_stay_as_they_are, the_lengths, the_numbers_of_the_lean_statements,
                                              the_random_chains]


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__)
def test_the_rules(check: Callable[[ModuleType], None]) -> None:
    check(imaging_rules)


def test_the_bound_is_reached_on_every_ring() -> None:
    """In one run on a ring all rows of a map have the same sum, so one pattern of errors makes every term largest at one
    sample: no smaller number would be a bound."""
    rng = random.Random(9)
    for _ in range(150):
        n = rng.randint(1, 9)
        kernels = [tuple(F(rng.randint(-3, 3), 2) for _ in range(rng.choice((1, 3, 5)))) for _ in range(rng.randint(1, 4))]
        maps, own = [matrix(k, n, "ring") for k in kernels], [F(rng.randint(0, 4), 3) for _ in kernels]
        d0 = F(rng.randint(0, 3), 2)
        rest = [[[F(i == j) for j in range(n)] for i in range(n)]]
        for a in reversed(maps):
            rest.insert(0, product(rest[0], a))
        v = [d0 * (1 if x >= 0 else -1) for x in rest[0][0]]        # sample 0 at the end
        for a, e, t in zip(maps, own, rest[1:]):
            v = [sum((x * y for x, y in zip(r, v)), F(0)) + e * (1 if t[0][p] >= 0 else -1) for p, r in enumerate(a)]
        stages = [stencil(f"s{i}", *k, factor=F(9), e=e) for i, (k, e) in enumerate(zip(kernels, own))]
        assert max(map(abs, v)) == v[0] == imaging_rules.composed_bound(chain(imaging_rules, stages, d0=d0, width=n))


def test_no_run_of_a_chain_with_clamps_ends_above_the_bound() -> None:
    """The two runs of the clamp example, then random ones, borders and clamps as the plan says, started where clamps act."""
    rng = random.Random(10)

    def send(v: list[F], stages: list[Plan], own: list[list[F]]) -> list[F]:
        for s, e in zip(stages, own):
            v = [sum((x * y for x, y in zip(r, v)), F(0)) + s["offset"] for r in matrix(s["kernel"], len(v), s["border"])]
            v = [x + y for x, y in zip([min(max(x, F(0)), F(255)) for x in v] if s["clamp"] else v, e)]
        return v

    def distance(u: list[F], v: list[F]) -> F:
        return max(abs(a - b) for a, b in zip(u, v))

    example = [{**BLUR, "offset": 65, "clamp": True}, {**SHARPEN, "offset": 0}]
    none = [[F(0)] * 8] * 2
    one, two = [F(255)] * 4 + [F(1)] + [F(255)] * 3, [F(255)] * 3 + [F(254), F(0), F(254)] + [F(255)] * 2
    assert (distance(one, two), distance(send(one, example, none), send(two, example, none))) == (F(1), F(2))
    close = 0
    for _ in range(400):
        n, border = rng.randint(2, 9), rng.choice(("ring", "edge"))
        stages = [stencil(f"s{i}", *(F(rng.randint(-2, 2)) for _ in range(3)), factor=F(9), border=border, e=F(rng.randint(0, 2)),
                          clamp=rng.random() < 0.4) for i in range(rng.randint(1, 3))]
        plans = [{**s, "offset": rng.choice((0, 0, 65, 255))} for s in stages]
        u = [F(rng.choice((0, 0, 255, 255, 128))) for _ in range(n)]
        v = [x + rng.choice((-1, 1)) for x in u]
        off = [[F(0)] * n for _ in stages]
        on = [[s["e"] * rng.choice((-1, 1)) for _ in range(n)] for s in stages]
        end, bound = distance(send(u, plans, off), send(v, plans, on)), imaging_rules.composed_bound(chain(imaging_rules, stages, d0=F(1), width=n))
        assert end <= bound
        close += end == bound
    assert close > 10


@pytest.mark.parametrize("more", [{"kind": "gauss"}, {"kind": "gauss", "kernel": None}, {"border": "mirror"}, {"axis": "z"}, {"encode": "jpeg"}, {"e_source": "guess"}, {"kernel": None},
                                  {"kernel": ()}, {"table": (0, 1)}, {"kind": "other"}, {"factor": F(-1)}, {"e": F(-1)}, {"kernel": (0.5, 0.5)}, {"factor": 1.0},
                                  {"e": True}, {"e": "1/2"}, {"clamp": 0}, {"rounded": 1}], ids=str)
def test_a_stage_that_cannot_be_read_is_refused(more: Plan, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = in_memory(RULES.read_text(encoding="utf-8"), monkeypatch)
    mod.Stage(**BLUR)
    with pytest.raises((TypeError, ValueError)):
        mod.Stage(**{**BLUR, **more})


@pytest.mark.parametrize("more", [{"d0": F(-1)}, {"d0": 0.5}, {"width": 0}, {"width": F(8)}, {"width": True}, {"level_source": "two"}, {"bound": 2.5}], ids=str)
def test_a_chain_that_cannot_be_read_is_refused(more: Plan, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = in_memory(RULES.read_text(encoding="utf-8"), monkeypatch)
    chain(mod, MAIN)
    with pytest.raises((TypeError, ValueError)):
        chain(mod, MAIN, **more)


def test_no_value_that_is_not_an_exact_fraction_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = in_memory(RULES.read_text(encoding="utf-8"), monkeypatch)
    c = chain(mod, MAIN)
    mod.check_composed(c, F(5, 2))
    mod.check_composed(chain(mod, [DECODE]), 1)                 # a whole number is exact, too
    for value in (2.5, "5/2", None):
        assert refused(lambda: mod.check_composed(c, value)).startswith("composed_bound_mismatch: ")
    for missing, reason in (({"e": None}, "own_error_missing"), ({"factor": None}, "factor_missing")):
        assert refused(lambda: mod.check_composed(chain(mod, [{**DECODE, **missing}]), F(1))).startswith(f"{reason}: ")


# (label, old, new): weakened copies of imaging_rules.py. Each fails one of CHECKS.
SABOTAGES = [
    ("clamp ignored", " and stages[j].clamp is False\n", "\n"),
    ("clamp not stated read as none", "stages[j].clamp is False", "stages[j].clamp is not True"),
    ("every border a ring", 's % n if border == "ring" else min(max(s, 0), n - 1)', "s % n"),
    ("two borders in one run", "stages[j].border == stages[j + 1].border is not None", "stages[j].border is not None is not stages[j + 1].border"),
    ("border not stated read as a repeated one", "if s.border is None or chain.width is None:", "if chain.width is None:"),
    ("two axes in one run", " and stages[j].axis == stages[j + 1].axis\n", "\n"),
    ("width ignored", "min(chain.width, longest))\n    top", "longest)\n    top"),
    ("width ignored after blocks", 'top = min(chain.width, longest) if s.axis == "x" else longest', "top = longest"),
    ("blocks keep the length", 'shorter = any(x.kind == "blocks" for x in chain.stages[:first])', "shorter = False"),
    ("columns as long as rows", 'if s.axis == "x" and not shorter:', "if not shorter:"),
    ("too few samples", "longest = 4 * sum(len(k) // 2 for k in kernels) + 3", "longest = sum(len(k) // 2 for k in kernels) + 1"),
    ("one sample short", "longest // 2) + 1))", "longest // 2)))"),
    ("own factor counted", "s.e * _later(chain, i + 1)", "s.e * _later(chain, i)"),
    ("start error left out", "total = F(chain.d0) * _later(chain, 0)", "total = F(0)"),
    ("signs kept", "sum(map(abs, row.values()))", "sum(row.values())"),
    ("signs kept, one kernel", "abs(F(w)) for w in kernels[0]", "F(w) for w in kernels[0]"),
    ("signs kept, table", "abs(F(b) - a) for", "F(b) - a for"),
    ("denominators lost", "return F(best, scale)", "return F(best)"),
    ("value above the bound accepted", "or value != true:", "or value < true:"),
    ("rule 1 off", "elif rounded > 1:", "elif rounded > 9:"),
    ("rule 2 off", 'chain.level_source == "previous_level"', 'chain.level_source == "off"'),
    ("rule 3 off", "if lossy > 1:", "if lossy > 9:"),
    ("rule 4 off, missing", "        if s.factor is None:\n            yield", "        if False:\n            yield"),
    ("rule 4 off, understated", "elif s.factor < (true := _factor(chain, i, i)):", "elif s.factor < (true := F(0)):"),
    ("own error not asked for", 's.e is None and (s.encode == "lossy" or chain.bound is not None)', "False"),
    ("own error asked for beside loss only", '(s.encode == "lossy" or chain.bound is not None)', 's.encode == "lossy"'),
    ("a smaller limit for rounding", "HALF = F(1, 2)", "HALF = F(12, 25)"),
    ("rounding not checked", "s.e < HALF", "s.e < 0"),
    ("a proved error below 1/2", 's.e_source != "measured"', 's.e_source == "declared"'),
    ("bound not checked", "if chain.bound < true:", "if chain.bound < 0:"),
    ("equal bound refused", "if chain.bound < true:", "if chain.bound <= true:"),
    ("clamp left out read as none", "    clamp: bool | None = None\n", "    clamp: bool | None = False\n"),
    ("border left out read as a ring", "    border: str | None = None\n", '    border: str | None = "ring"\n'),
    ("width left out read as 8", "    width: int | None = None\n", "    width: int | None = 8\n"),
    ("own error left out read as 0", "    e: Exact | None = None\n", "    e: Exact | None = 0\n"),
    ("factor left out read as 0", "    factor: Exact | None = None\n", "    factor: Exact | None = 0\n"),
    ("source left out read as measured", "    e_source: str | None = None\n", '    e_source: str | None = "measured"\n'),
    ("level left out read as from level 0", "    level_source: str | None = None\n", '    level_source: str | None = "base"\n'),
    ("a constant table with the factor -1", "t[1:])), default=F(0))", "t[1:])), default=F(-1))"),
    ("a run of tables", 'stages[j].kind == stages[j + 1].kind == "stencil"', "stages[j].kind == stages[j + 1].kind"),
    ("a run that takes in a table", 'stages[j].kind == stages[j + 1].kind == "stencil"', 'stages[j].kind == "stencil"'),
    ("a run without a border", "stages[j].border == stages[j + 1].border is not None", "stages[j].border == stages[j + 1].border"),
    ("kind not checked", '        _word("kind", self.kind, KINDS)\n', ""),
    ("two rounded stages allowed", "elif rounded > 1:", "elif rounded > 2:"),
    ("a rounded stage without e compared", "s.rounded and s.e is not None and s.e < HALF", "s.rounded and s.e < HALF"),
    ("own error always asked for", 's.e is None and (s.encode == "lossy" or chain.bound is not None)', "s.e is None"),
    ("the last rule named", "asked[0][0] if asked", "asked[-1][0] if asked"),
    ("another word for a missing factor", 'Refused("factor_missing",', 'Refused("factor_missing_here",'),
    ("another word for a missing error", 'Refused("own_error_missing",', 'Refused("own_error_missing_here",'),
    ("a stage that can be changed", "@dataclass(frozen=True)\nclass Stage:", "@dataclass\nclass Stage:"),
    ("a chain that can be changed", "@dataclass(frozen=True)\nclass Chain:", "@dataclass\nclass Chain:"),
    ("a violation that can be changed", "@dataclass(frozen=True)\nclass Violation:", "@dataclass\nclass Violation:"),
]


def test_an_unchanged_copy_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """So a copy of the table below fails for its change and not because it is a copy."""
    copy = in_memory(RULES.read_text(encoding="utf-8"), monkeypatch)
    for check in CHECKS:
        check(copy)


@pytest.mark.parametrize("old,new", [s[1:] for s in SABOTAGES], ids=[s[0] for s in SABOTAGES])
def test_a_weakened_copy_fails(old: str, new: str, monkeypatch: pytest.MonkeyPatch) -> None:
    src = RULES.read_text(encoding="utf-8")
    assert src.count(old) == 1, old
    copy = in_memory(src.replace(old, new), monkeypatch)
    failed = 0
    for check in CHECKS:
        try:
            check(copy)
        except (AssertionError, ValueError, TypeError, IndexError):
            failed += 1
            break
    assert failed


def test_the_rules_use_exact_numbers_only() -> None:
    assert not re.search(r"float|\d\.\d|\bround\(|import math\b|numpy", re.sub(r"v0\.1\.9", "", RULES.read_text(encoding="utf-8")))


# ------------------------------------------------------------------------------------------- the Lean text and its pin

def load_readers() -> ModuleType:
    """A copy of tests/test_image_dynamics.py of its own, whose readers of the module's text (`lean_text`, `swapped`) read
    the module of this step."""
    path = Path(__file__).resolve().with_name("test_image_dynamics.py")
    spec = importlib.util.spec_from_file_location("pin_readers_for_imaging_compose", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    setattr(mod, "LEAN", LEAN)
    return mod


PIN = load_readers()
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib


def test_every_statement_in_the_text_is_the_pinned_one() -> None:
    text, pin = PIN.lean_text(), PIN.pinned(SOURCE_PIN)
    now = [*PIN.source_statements(text), PIN.code_line(text)]
    assert "namespace Custodes.Imaging" in now
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def stated_names(lines: list[str]) -> list[str]:
    return [m[1] for x in lines if (m := re.search(r"\b(?:theorem|lemma|def) (\w+)", x))]


def test_the_two_pins_name_the_same_declarations() -> None:
    text = stated_names(PIN.pinned(SOURCE_PIN))
    lines = [x.replace("Custodes.Imaging.", "", 1).split()[:2] for x in PIN.pinned(ELABORATED_PIN)]
    lean = {name for kind, name in lines if kind not in ("part", "explicit", "equation")}
    assert lean == {*text, "blurR.congr_simp", "ringIx.congr_simp", "sharpenR.congr_simp"}      # the simplifier of Lean makes these three
    assert len(text) == len(set(text)) == 39
    assert lean <= {name for kind, name in lines if kind == "explicit"}


def test_the_text_has_no_open_proof_and_no_quotation_mark() -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", PIN.lean_text())


# (label, the declarations whose pins must differ, the changes): weaker statements with their proofs repaired. Lean accepts
# the module with all of them at once and with the standard axioms (a lean_kernel test below), so only the pins tell.
WEAKENED: list[tuple[str, list[str], list[tuple[str, str]]]] = [
    ("runs that start alike", ["composed_bound"], [
        ("(h0 : dist (y 0) (x 0) ≤ d₀) (hK0", "(h0' : y 0 = x 0) (hd : 0 ≤ d₀) (hK0"),
        ("  have key : ∀ k ≤ n, dist", "  have h0 : dist (y 0) (x 0) ≤ d₀ := by rw [h0', dist_self]; exact hd\n  have key : ∀ k ≤ n, dist")]),
    ("at least one stage", ["tail_dist_le"], [
        ("(T : ∀ i, X i → Z) (L : ℕ → ℝ)\n", "(T : ∀ i, X i → Z) (L : ℕ → ℝ) (_hn : 0 < n)\n")]),
    ("factors equal to the products", ["composed_le_stacked"], [
        ("(hK : ∀ i ≤ n, K i ≤ ∏ j ∈ Ico i n, L j) :", "(hK' : ∀ i ≤ n, K i = ∏ j ∈ Ico i n, L j) :"),
        ("  refine add_le_add (mul_le_mul_of_nonneg_left ?_ hd)", "  have hK := fun i hi => (hK' i hi).le\n  refine add_le_add (mul_le_mul_of_nonneg_left ?_ hd)")]),
    ("no offset inside", ["affine_comp"], [("(d : Fin k → ℝ) (u : Fin l → ℝ) :", "(d : Fin k → ℝ) (_hd : d = 0) (u : Fin l → ℝ) :")]),
    ("the instance with 4", ["composed_instance"], [("dist y₃ (blurR a (sharpenR a x)) ≤ 5 / 2 := by", "dist y₃ (blurR a (sharpenR a x)) ≤ 4 := by")]),
    ("factor 3", ["blur_sharpen_dist_le"], [
        ("(blurR a (sharpenR a v)) ≤ 3 / 2 * dist u v := by\n", "(blurR a (sharpenR a v)) ≤ 3 * dist u v := by\n  refine le_trans ?_ (mul_le_mul_of_nonneg_right (by norm_num : (3 / 2 : ℝ) ≤ 3) dist_nonneg)\n"),
        ("  have c := blur_sharpen_dist_le a y₁ x\n", "  have c := blur_sharpen_dist_le a y₁ x\n  have h3 : dist (blurR a (sharpenR a y₁)) (blurR a (sharpenR a x)) ≤ 3 := by linarith\n")]),
    ("clamp example with at most", ["clamp_breaks_composition"], [
        ("254, 0, 254, 255, 255]) = 2 := by", "254, 0, 254, 255, 255]) ≤ 2 := by"),
        ("    exact dist_eq_of_attained _ _ _ (by norm_num) (fun p => by fin_cases p <;> norm_num [abs_of_pos, abs_of_neg]) 4 (by norm_num [abs_of_pos, abs_of_neg])\n",
         "    exact (dist_eq_of_attained _ _ _ (by norm_num) (fun p => by fin_cases p <;> norm_num [abs_of_pos, abs_of_neg]) 4 (by norm_num [abs_of_pos, abs_of_neg])).le\n")]),
    ("twice the step", ["interp_image_dist_le"], [
        ("dist (fun p => interp t (u p)) (fun p => interp t (v p)) ≤ L * dist u v := by\n  have hL : 0 ≤ L := (abs_nonneg _).trans (h 0)\n",
         "dist (fun p => interp t (u p)) (fun p => interp t (v p)) ≤ 2 * L * dist u v := by\n  have hL : 0 ≤ L := (abs_nonneg _).trans (h 0)\n"
         "  refine le_trans ?_ (mul_le_mul_of_nonneg_right (by linarith : L ≤ 2 * L) dist_nonneg)\n")]),
    ("a table that starts at 0", ["checkTable_sound"], [("(h : checkTable T L = true) (r q", "(h : checkTable T L = true) (_h0 : T.getD 0 0 = 0) (r q")]),
    ("another table", ["table_instance"], [("checkTable [0, 2, 5, 9] 4 = true", "checkTable [0, 2, 5] 3 = true")]),
    ("another factor", ["table_factor_refused"], [("checkTable [0, 2, 5, 9] 3 = false", "checkTable [0, 2, 5, 9] 2 = false")]),
    ("only the count", ["drift_of_repeated_rounding"], [
        ("- n * (1 / 2)| = n / 2 := by\n  have h :", "- n * (1 / 2)| ≤ n / 2 := by\n  have h :"),
        ("by push_cast; ring, abs_of_nonneg (by positivity)]", "by push_cast; ring, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (n : ℝ) / 2)]")]),
]


@pytest.mark.parametrize("names,changes", [w[1:] for w in WEAKENED], ids=[w[0] for w in WEAKENED])
def test_a_weaker_statement_is_seen_in_the_text(names: list[str], changes: list[tuple[str, str]]) -> None:
    now = PIN.source_statements(PIN.swapped(*changes))
    assert sorted(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in now])) == sorted(names)


@pytest.mark.parametrize("old,new,names", [
    (" (hK0 : ∀ i ≤ n, 0 ≤ K i)", "", ["composed_bound"]),
    ("e i * K (i + 1)", "e i * K i", ["composed_bound", "composed_le_stacked"]),
    ("K (i + 1) * dist", "K i * dist", ["composed_bound"]),
    ("(ringIx a (r₂ + r₁))", "(ringIx a r₂)", ["stencil_ring_comp"]),
    ("r * (a - 1)", "r * a", ["ringIx"]),
    ("i.val + j.val = s.val then", "i.val = s.val then", ["convK"]),
    ("max 0 (min 255", "max 0 (min 256", ["clampedRun"]),
    ("decide (0 ≤ L) && ", "", ["checkTable"]),
    ("round ((s : ℝ) + 1 / 2)", "round ((s : ℝ) + 1 / 3)", ["halfShift"]),
], ids=["sign of K", "own factor counted", "own factor in the hypothesis", "center of the kernel", "ring index", "convolution", "clamp", "sign of L", "shift"])
def test_a_false_or_unproved_statement_is_seen_in_the_text(old: str, new: str, names: list[str]) -> None:
    """Each place in turn. A place inside a proof changes only the last line."""
    text, pin = PIN.lean_text(), PIN.pinned(SOURCE_PIN)
    seen: list[str] = []
    for m in re.finditer(re.escape(old), text):
        src = text[:m.start()] + new + text[m.end():]
        now = [*PIN.source_statements(src), PIN.code_line(src)]
        if "`" not in text[text.rfind("\n", 0, m.start()):m.start()]:          # a comment is no code
            assert now[-1] != pin[-1]
        seen += stated_names([x for x in pin[:-1] if x not in now])
    assert seen == names


# ------------------------------------------------------------------------------------------- the module compiles

def read_by_lean(source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used) and returns Lean's exit code, the axioms of
    every theorem the source states, every declaration as Lean elaborates it, and the output."""
    names = re.findall(r"^theorem (\w+)", source, re.M)
    copy = tmp_path / "ComposeCopy.lean"
    copy.write_text(source + "".join(f"\n#print axioms Custodes.Imaging.{n}" for n in names) + PIN.PRINT_STATEMENTS, encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(r"'Custodes\.Imaging\.(\w+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(r"'Custodes\.Imaging\.(\w+)' does not depend on any axioms", out)}
    assert set(found) == set(names) and len(names) == len(set(names)) > 0, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    rc, axioms, stated, out = read_by_lean(PIN.lean_text(), tmp_path)
    assert rc == 0 and ": warning" not in out and ": error" not in out, out
    assert {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = PIN.pinned(ELABORATED_PIN)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """The end of the main proof replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    rc, axioms, _, out = read_by_lean(PIN.swapped(("  exact key n le_rfl\n", "  sorry\n")), tmp_path)
    assert rc == 0, out
    assert {n for n, a in axioms.items() if "sorryAx" in a} == {"composed_bound"}, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_weaker_statements_that_lean_accepts_are_caught(tmp_path: Path) -> None:
    """Every row of WEAKENED at once: Lean accepts the module with the standard axioms, and both pins name each change."""
    src = PIN.swapped(*(change for _, _, changes in WEAKENED for change in changes))
    rc, axioms, stated, out = read_by_lean(src, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    names = sorted(n for _, names, _ in WEAKENED for n in names)
    gone = {x.split()[1].removeprefix("Custodes.Imaging.") for x in PIN.pinned(ELABORATED_PIN) if x not in stated}
    assert sorted(gone) == names, out
    assert sorted(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in PIN.source_statements(src)])) == names


# (claim, the answer of the checker): the two instances, and what each condition refuses
ANSWERS = [
    ("checkTable [0, 2, 5, 9] 4", True), ("checkTable [0, 2, 5, 9] 3", False), ("checkTable [0, 2, 5, 9] (399/100)", False),
    ("checkTable [9, 5, 2, 0] 4", True), ("checkTable [9, 5, 2, 0] 3", False), ("checkTable [4, 0, 0] 3", False),
    ("checkTable [7] 0", True), ("checkTable [] 0", True), ("checkTable [7] (-1)", False),
]
# a chain on the real numbers, 3 v and then v / 2, meets every hypothesis of `composed_bound`; its final distance is the bound
A_CHAIN = """
namespace Custodes.Imaging
theorem in_reach : dist (9 / 4 : ℝ) 0 ≤ 1 * (3 / 2) + ∑ i ∈ Finset.range 2, (1 / 2 : ℝ) * (fun i => if i = 0 then 3 / 2 else if i = 1 then 1 / 2 else 1 : ℕ → ℝ) (i + 1) :=
  composed_bound (X := fun _ => ℝ) (Z := ℝ) 2
    (fun i v => if i = 0 then 3 * v else v / 2) (fun i v => (if i = 0 then 3 * v else v / 2) + 1 / 2)
    (fun i v => if i = 0 then 3 / 2 * v else if i = 1 then v / 2 else v)
    (fun _ => 0) (fun i => if i = 0 then 1 else if i = 1 then 7 / 2 else 9 / 4) (fun _ => 1 / 2)
    (fun i => if i = 0 then 3 / 2 else if i = 1 then 1 / 2 else 1) 1
    (fun i hi v => by interval_cases i <;> norm_num <;> ring) (fun i hi => by interval_cases i <;> norm_num)
    (fun i hi => by interval_cases i <;> norm_num) (by norm_num) (fun i hi => by interval_cases i <;> norm_num)
    (by norm_num [Real.dist_eq]) (fun i hi => by interval_cases i <;> norm_num [Real.dist_eq])
    (fun i hi => by interval_cases i <;> norm_num [Real.dist_eq])
theorem reached : dist (9 / 4 : ℝ) 0 = 1 * (3 / 2) + 1 / 2 * (1 / 2) + 1 / 2 * 1 := by norm_num [Real.dist_eq]
end Custodes.Imaging
"""


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_kernel_gives_the_answers_and_refuses_the_opposite_ones(tmp_path: Path) -> None:
    lines = [f"example : Custodes.Imaging.{claim} = {str(right == says).lower()} := by decide +kernel"
             for right in (True, False) for claim, says in ANSWERS]
    copy = tmp_path / "Answers.lean"
    text = "import Mathlib.Tactic.IntervalCases\n" + PIN.lean_text() + A_CHAIN
    copy.write_text(text + "\n".join(lines) + "\n#print axioms Custodes.Imaging.in_reach\n#print axioms Custodes.Imaging.reached\n",
                    encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    first = text.count("\n") + 1 + len(ANSWERS)          # the line of the first opposite answer
    wrong = [int(x) for x in re.findall(r"Answers\.lean:(\d+):\d+: error", r.stdout)]
    assert wrong == list(range(first, first + len(ANSWERS))), r.stdout + r.stderr
    axioms = re.findall(r"'Custodes\.Imaging\.(\w+)' depends on axioms: \[([^\]]*)\]", r.stdout)
    assert [n for n, _ in axioms] == ["in_reach", "reached"], r.stdout
    assert all(set(re.split(r",\s*", a)) <= PIN.STANDARD for _, a in axioms), r.stdout
