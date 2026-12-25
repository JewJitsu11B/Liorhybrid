"""Mutation-killing tests for custodes_cert/specs.py (the F0, F1 and F2 spec registry: decoders, Lean renderers
and producers).

In-process only, so tools/mutmut_run.sh can stage this file. The renderers are pinned by tests/test_mut_emit.py
(golden hashes of every bundled certificate); this file covers the rest:

- every producer of specs.py reproduces its bundled self-test certificate exactly from the certificate's own
  inputs (the bundled certificates were produced this way and are checked by the Lean kernel in the self-test),
  and refuses each false claim with its named reason;
- every decoder refuses each malformed field with its named reason, and accepts the boundary values;
- the literal helpers render exact text on cases the bundled certificates do not reach."""
from __future__ import annotations

import copy
import json
import sys
from collections.abc import Callable
from fractions import Fraction as F
from math import prod
from pathlib import Path
from typing import Any, TypeGuard, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import games, lp, schema, specs  # noqa: E402
from custodes_cert.schema import SchemaError  # noqa: E402

PRIV: Any = specs   # the module's private helpers, tested by name
CERTS = Path(specs.__file__).resolve().parent / "selftest_certs"   # next to the module under test

# producer arguments, by spec id: the keys of the decoded certificate passed in order
ARGS: dict[str, tuple[str, ...]] = {
    "Q.unique_solve": ("A", "b"), "Q.inverse": ("A",), "Q.det": ("A",), "Q.posdef": ("A",), "Q.nullity": ("A",),
    "QI.unitary": ("A",), "QI.posdef": ("A",), "QI.spin": ("M",), "Fin.monoid": ("T", "e"), "Q.singular": ("A",),
    "Q.lp_optimal": ("A", "b", "c"), "Q.lp_infeasible": ("A", "b"), "Q.lp_unbounded": ("A", "b", "c"),
    "Q.game_pure_nash": ("s", "u"), "Q.game_no_pure_nash": ("s", "u"), "Q.game_mixed_nash": ("s", "u"),
    "Q.game_eps_nash": ("s", "u", "sigma"), "Q.game_dominated": ("s", "u", "i", "a"),
    "Q.game_undominated": ("s", "u", "i", "a"), "Q.game_pareto_efficient": ("s", "u", "p"),
    "Q.game_pareto_dominated": ("s", "u", "p"), "Q.game_correlated": ("s", "u", "pi"),
    "Q.game_not_correlated": ("s", "u", "pi"), "Q.game_zero_sum_value": ("s", "u"),
    "Q.game_interval_accept": ("s", "lo", "hi", "p"), "Q.game_interval_reject": ("s", "lo", "hi", "p"),
    "Q.game_interval_abstain": ("s", "lo", "hi", "p")}


def bundled() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(CERTS.glob("*.json")):
        c: dict[str, Any] = json.loads(p.read_text())
        if c["spec_id"] in ARGS:
            out[p.stem] = c
    return out


B = bundled()


def dec(name: str) -> Any:
    c = B[name]
    return specs.get(c["spec_id"]).decode(c["data"])  # type: ignore[attr-defined]


def data(name: str) -> dict[str, Any]:
    return copy.deepcopy(B[name]["data"])


def refused(spec_id: str, d: dict[str, Any], msg: str) -> None:
    with pytest.raises(SchemaError) as ei:
        specs.get(spec_id).decode(d)  # type: ignore[attr-defined]
    assert str(ei.value) == msg


# ---------------------------------------------------------------- producers

def test_every_f0_spec_has_a_bundled_certificate() -> None:
    assert {c["spec_id"] for c in B.values()} == set(ARGS)
    assert len(B) == 28


@pytest.mark.parametrize("name", sorted(B))
def test_producer_reproduces_the_bundled_certificate(name: str) -> None:
    c = B[name]
    d = dec(name)
    args = [d[k] for k in ARGS[c["spec_id"]]]
    assert specs.PRODUCERS[c["spec_id"]](*args) == c["data"]
    made = specs.produce(c["spec_id"], *args)
    assert made == schema.make(c["spec_id"], c["field"], c["data"])
    assert made["spec_id"] == c["spec_id"] and made["field"] == c["field"]


def test_producers_with_their_optional_arguments() -> None:
    pn, mx, co = dec("game_pure_nash"), dec("game_mixed_nash"), dec("game_correlated")
    assert specs.QGamePureNash.produce(pn["s"], pn["u"], [1, 1]) == B["game_pure_nash"]["data"]
    assert specs.QGameMixedNash.produce(mx["s"], mx["u"], mx["sigma"]) == B["game_mixed_nash"]["data"]
    assert specs.QGameCorrelated.produce(co["s"], co["u"]) == {
        "s": [2, 2], "u": [["0", "7", "2", "6"], ["0", "2", "7", "6"]], "pi": ["0", "1/4", "1/4", "1/2"]}


def _game_search(result: object) -> Callable[[object, object], object]:
    """A stand-in for a search over a game (s, u) with a fixed result."""
    def stand_in(s: object, u: object) -> object:
        return result

    return stand_in


def _interval_verdict(result: object) -> Callable[[object, object, object, object], object]:
    """A stand-in for games.interval_verdict with a fixed result."""
    def stand_in(s: object, lo: object, hi: object, p: object) -> object:
        return result

    return stand_in


def _err(exc: type[Exception], msg: str, f: Any, *a: Any) -> None:
    with pytest.raises(exc) as ei:
        f(*a)
    assert str(ei.value) == msg


def test_game_producers_refuse_false_claims() -> None:
    S = specs
    pn, npn, mx, ep = dec("game_pure_nash"), dec("game_no_pure_nash"), dec("game_mixed_nash"), dec("game_eps_nash")
    _err(SchemaError, "no pure Nash equilibrium", S.QGamePureNash.produce, npn["s"], npn["u"])
    _err(SchemaError, "[0, 0] is not a pure Nash equilibrium", S.QGamePureNash.produce, pn["s"], pn["u"], [0, 0])
    _err(SchemaError, "[] is not a pure Nash equilibrium", S.QGamePureNash.produce, pn["s"], pn["u"], [])
    _err(SchemaError, "[1, 1] is a pure Nash equilibrium", S.QGameNoPureNash.produce, pn["s"], pn["u"])
    _err(SchemaError, "sigma is not a mixed Nash equilibrium", S.QGameMixedNash.produce, mx["s"], mx["u"],
         [[F(1), F(0)], [F(1), F(0)]])
    _err(SchemaError, "sigma is not a mixed Nash equilibrium", S.QGameMixedNash.produce, mx["s"], mx["u"],
         [[F(1), F(1)], [F(1, 2), F(1, 2)]])
    _err(SchemaError, "sigma is not a mixed profile", S.QGameEpsNash.produce, ep["s"], ep["u"],
         [[F(1)], [F(1, 2), F(1, 4), F(1, 4)]])
    ud, dm = dec("game_undominated"), dec("game_dominated")
    _err(SchemaError, "strategy 1 of player 0 is not strictly dominated", S.QGameDominated.produce,
         ud["s"], ud["u"], 0, 1)
    _err(SchemaError, "strategy 0 of player 0 is strictly dominated", S.QGameUndominated.produce,
         dm["s"], dm["u"], 0, 0)
    pe, pd = dec("game_pareto_efficient"), dec("game_pareto_dominated")
    _err(SchemaError, "[0, 0] Pareto-dominates [1, 1]", S.QGameParetoEfficient.produce, pd["s"], pd["u"], [1, 1])
    _err(SchemaError, "[0, 0] is Pareto efficient", S.QGameParetoDominated.produce, pe["s"], pe["u"], [0, 0])
    co, nc = dec("game_correlated"), dec("game_not_correlated")
    _err(SchemaError, "pi is not a correlated equilibrium", S.QGameCorrelated.produce, nc["s"], nc["u"], nc["pi"])
    _err(SchemaError, "pi is a correlated equilibrium", S.QGameNotCorrelated.produce, co["s"], co["u"], co["pi"])
    _err(SchemaError, "not a two-player zero-sum game", S.QGameZeroSumValue.produce, pn["s"], pn["u"])
    ia, ir = dec("game_interval_accept"), dec("game_interval_reject")
    _err(SchemaError, "the verdict for [0, 0] is reject, not accept", S.QGameIntervalAccept.produce,
         ir["s"], ir["lo"], ir["hi"], ir["p"])
    _err(SchemaError, "the verdict for [1, 1] is accept, not reject", S.QGameIntervalReject.produce,
         ia["s"], ia["lo"], ia["hi"], ia["p"])
    _err(SchemaError, "the verdict for [1, 1] is accept, not abstain", S.QGameIntervalAbstain.produce,
         ia["s"], ia["lo"], ia["hi"], ia["p"])
    for f in (S.QGameIntervalAccept.produce, S.QGameIntervalReject.produce, S.QGameIntervalAbstain.produce):
        _err(SchemaError, "the box is empty: some lo exceeds its hi", f, ia["s"], ia["hi"], ia["lo"], ia["p"])


def test_zero_sum_value_error_is_a_schema_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(s: object, u: object) -> object:
        raise ValueError("planted message")

    monkeypatch.setattr(games, "zero_sum_value", boom)
    zs = dec("game_zero_sum_value")
    with pytest.raises(SchemaError) as ei:
        specs.QGameZeroSumValue.produce(zs["s"], zs["u"])
    assert str(ei.value) == "planted message" and isinstance(ei.value.__cause__, ValueError)


def test_mixed_producer_with_no_equilibrium_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(games, "mixed_nash_2p", _game_search(None))
    mx = dec("game_mixed_nash")
    _err(SchemaError, "no mixed equilibrium found", specs.QGameMixedNash.produce, mx["s"], mx["u"])
    # a given sigma does not consult the search
    assert specs.QGameMixedNash.produce(mx["s"], mx["u"], mx["sigma"]) == B["game_mixed_nash"]["data"]


def test_pure_nash_producer_rejects_a_found_profile_that_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    pn = dec("game_pure_nash")
    monkeypatch.setattr(games, "pure_nash", _game_search((0, 0)))
    _err(SchemaError, "no pure Nash equilibrium", specs.QGamePureNash.produce, pn["s"], pn["u"])
    monkeypatch.setattr(games, "pure_nash", _game_search(None))
    assert specs.QGameNoPureNash.produce(pn["s"], pn["u"]) == {"s": [2, 2], "u": B["game_pure_nash"]["data"]["u"]}


def test_lp_and_matrix_producers_refuse_false_claims() -> None:
    S = specs
    lo, li, lu = dec("lp_optimal"), dec("lp_infeasible"), dec("lp_unbounded")
    _err(SchemaError, "the program is infeasible, not optimal", S.QLpOptimal.produce, li["A"], li["b"],
         [F(0)] * len(li["A"][0]))
    _err(SchemaError, "the program is optimal, not infeasible", S.QLpInfeasible.produce, lo["A"], lo["b"])
    _err(SchemaError, "the program is optimal, not unbounded", S.QLpUnbounded.produce, lo["A"], lo["b"], lo["c"])
    _err(SchemaError, "the program is unbounded, not optimal", S.QLpOptimal.produce, lu["A"], lu["b"], lu["c"])
    _err(ValueError, "matrix is nonsingular: no kernel vector", S.QSingular.produce, dec("inverse")["A"])


def test_det_producer_without_and_with_swaps() -> None:
    assert "swaps" not in specs.QDet.produce(dec("det")["A"])
    assert specs.QDet.produce(dec("det_pivot")["A"])["swaps"] == B["det_pivot"]["data"]["swaps"]
    swaps: Any = specs.QDet.produce(dec("det_pivot")["A"])["swaps"]
    assert all(isinstance(p, list) for p in swaps)


def test_get_refuses_an_unknown_spec() -> None:
    _err(SchemaError, "unknown spec_id 'Q.nope'", specs.get, "Q.nope")
    assert specs.get("Q.det") is specs.SPECS["Q.det"]


# ---------------------------------------------------------------- decoders: exact values and shapes

def _enc(v: Any) -> object:
    if isinstance(v, F):
        return schema.enc_q(v)
    if isinstance(v, (tuple, list)):
        items: list[Any] = list(cast("list[Any]", v))
        return [_enc(x) for x in items]
    return v


DATA_KEY = {"Qm": "Q", "Λ": "L"}     # decoded key -> certificate key, where they differ


@pytest.mark.parametrize("name", sorted(B))
def test_decoder_keys_and_values(name: str) -> None:
    c = B[name]
    sp: Any = specs.get(c["spec_id"])
    d: dict[str, Any] = sp.decode(c["data"])
    spec_class: Any = type(specs.get(c["spec_id"]))
    typed_dict: Any = spec_class.__orig_bases__[0].__args__[0]
    assert set(d) == set(cast("dict[str, Any]", typed_dict.__annotations__))
    for k, v in d.items():
        src = DATA_KEY.get(k, k)
        if src in c["data"]:
            assert _enc(v) == c["data"][src], (name, k)
        elif k == "swaps":
            assert v == [] and "swaps" not in c["data"]
    if "s" in d:
        assert d["N"] == len(d["s"]) and d["P"] == prod(d["s"])
    for k in ("n", "m"):
        if k in d:
            assert isinstance(d[k], int)
    if c["spec_id"] in ("Q.inverse", "Q.det", "Q.posdef", "Q.nullity", "QI.unitary", "QI.posdef", "Q.singular"):
        assert d["n"] == len(c["data"]["A"])
    if c["spec_id"] in ("Q.unique_solve", "Q.lp_optimal", "Q.lp_infeasible", "Q.lp_unbounded"):
        assert (d["n"], d["m"]) == ((len(c["data"]["A"]), len(c["data"]["A"][0])) if c["spec_id"] == "Q.unique_solve"
                                    else (len(c["data"]["A"][0]), len(c["data"]["A"])))
    if c["spec_id"] == "Q.nullity":
        assert (d["k"], d["r"]) == (c["data"]["k"], c["data"]["r"])
    if c["spec_id"] == "Fin.monoid":
        assert d["n"] == len(c["data"]["T"])


# Variants of one list field that every decoder must refuse: one element more or less, one column more in every
# row, one row and one column more. Exempt: the swaps list (a repeated or a dropped swap can be valid) and the
# row-and-column growth of a monoid table (a bigger table of in-range entries is a valid table), of the one matrix
# of a unitary certificate (any square size is well formed), and a column more in an infeasibility certificate's A
# (no other field is indexed by the columns).
EXEMPT = {("det_pivot", "swaps", v) for v in ("more", "less", "col", "both")} | {
    ("monoid_z4", "T", "both"), ("unitary", "A", "both"), ("lp_infeasible", "A", "col")}


def _is_list(v: object) -> TypeGuard[list[Any]]:
    return isinstance(v, list)


def _variants(v: list[Any]) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {"more": v + [copy.deepcopy(v[-1])] if v else [], "less": v[:-1] if v else []}
    if v and all(_is_list(r) and r for r in v):
        col: list[Any] = [r + [copy.deepcopy(r[-1])] for r in v]
        out["col"] = col
        out["both"] = col + [copy.deepcopy(col[-1])]
    return out


CASES = [(name, k, var) for name in sorted(B) for k, val in sorted(B[name]["data"].items()) if _is_list(val)
         and val for var in _variants(val) if (name, k, var) not in EXEMPT]


@pytest.mark.parametrize("name,key,var", CASES)
def test_decoder_refuses_a_wrong_shape(name: str, key: str, var: str) -> None:
    d = data(name)
    d[key] = _variants(d[key])[var]
    with pytest.raises(SchemaError):
        specs.get(B[name]["spec_id"]).decode(d)  # type: ignore[attr-defined]


def test_shape_cases_cover_every_list_field() -> None:
    assert len(CASES) > 200


# ---------------------------------------------------------------- decoders: named refusals and boundaries

def test_square_and_swaps() -> None:
    refused("Q.inverse", {"A": [["1", "2"]], "B": [["1"]]}, "A must be square")
    refused("Q.inverse", {"A": [["1"]], "B": [["1", "2"]]}, "expected 1 columns")
    refused("Q.inverse", {"A": [["1"]], "B": [["1"], ["2"]]}, "expected 1 rows, got 2")
    d = data("det_pivot")
    n = len(d["A"])
    for sw, msg in (([], "swaps must be a nonempty list (omit the key for no swaps)"),
                    ("x", "swaps must be a nonempty list (omit the key for no swaps)"),
                    ([[1, 1]], "bad swap [1, 1]: need [i, j] with 0 <= i < j < n"),
                    ([[0, n]], f"bad swap [0, {n}]: need [i, j] with 0 <= i < j < n"),
                    ([[-1, 1]], "bad swap [-1, 1]: need [i, j] with 0 <= i < j < n"),
                    ([[0, 1, 2]], "bad swap [0, 1, 2]: need [i, j] with 0 <= i < j < n"),
                    ([[0, "1"]], "bad swap [0, '1']: need [i, j] with 0 <= i < j < n"),
                    ([[0, True]], "bad swap [0, True]: need [i, j] with 0 <= i < j < n"),
                    ([7], "bad swap 7: need [i, j] with 0 <= i < j < n")):
        d["swaps"] = sw
        refused("Q.det", d, msg)
    d["swaps"] = [[0, n - 1]]
    assert specs.get("Q.det").decode(d)["swaps"] == [(0, n - 1)]  # type: ignore[attr-defined]


def test_nullity_counts() -> None:
    eye = [["1", "0"], ["0", "1"]]
    ok0: dict[str, Any] = {"A": eye, "N": [[], []], "P": [], "Q": eye, "R": eye, "k": 0, "r": 2}
    assert specs.get("Q.nullity").decode(ok0)["k"] == 0  # type: ignore[attr-defined]
    ok_r0: dict[str, Any] = {"A": [["0"]], "N": [["1"]], "P": [["1"]], "Q": [[]], "R": [], "k": 1, "r": 0}
    assert specs.get("Q.nullity").decode(ok_r0)["r"] == 0  # type: ignore[attr-defined]
    for k, r in ((-1, 2), (0, -1), ("0", 2), (0, "2"), (None, 2), (0, None), (-1, -1)):
        refused("Q.nullity", {**ok0, "k": k, "r": r}, "k, r must be non-negative integers")


def test_monoid_table() -> None:
    T = [[0, 1], [1, 0]]
    assert specs.get("Fin.monoid").decode({"T": T, "e": 1}) == {"T": T, "e": 1, "n": 2}  # type: ignore[attr-defined]
    bad_tables: list[Any] = ["x", [], None]
    for t in bad_tables:
        refused("Fin.monoid", {"T": t, "e": 0}, "T must be a non-empty table")
    for t in ([[0, 1], [1]], [[0, 1], [1, 2]], [[0, 1], [1, -1]], [[0, 1], [1, "0"]], [[0, 1], "ab"], [[0], [0]],
              [[0, 5], [1, 0]]):
        refused("Fin.monoid", {"T": t, "e": 0}, "T must be an n×n table of integers in [0, n)")
    for e in (2, -1, "0", None, 5):
        refused("Fin.monoid", {"T": T, "e": e}, "e out of range")


def test_lp_core() -> None:
    empties: list[list[Any]] = [[], [[]]]
    for a in empties:
        refused("Q.lp_infeasible", {"A": a, "b": ["1"], "y": ["1"]}, "A must have at least one row and one column")
    one = specs.get("Q.lp_infeasible").decode({"A": [["1"]], "b": ["-1"], "y": ["1"]})  # type: ignore[attr-defined]
    assert (one["m"], one["n"]) == (1, 1)
    wide = specs.get("Q.lp_optimal").decode(  # type: ignore[attr-defined]
        {"A": [["1", "2"]], "b": ["1"], "c": ["1", "1"], "x": ["1", "0"], "y": ["1"], "v": "1"})
    assert (wide["m"], wide["n"]) == (1, 2)


def test_unique_solve_shapes() -> None:
    empty = specs.get("Q.unique_solve").decode({"A": [], "B": [], "x": [], "b": []})  # type: ignore[attr-defined]
    assert (empty["n"], empty["m"]) == (0, 0)
    rect = {"A": [["1", "0"], ["0", "1"], ["1", "1"]], "B": [["1", "0", "0"], ["0", "1", "0"]],
            "x": ["1", "2"], "b": ["1", "2", "3"]}
    d = specs.get("Q.unique_solve").decode(rect)  # type: ignore[attr-defined]
    assert (d["n"], d["m"]) == (3, 2)
    sp = specs.get("Q.unique_solve")
    body = sp.render(rect, None, "intlist")
    assert body == sp.render(rect, None, "matrix") == sp.render(rect, None, "auto")
    assert "def A : Matrix (Fin 3) (Fin 2) ℚ" in body and "theorem cert : checkUniqueSol A B x b = true" in body


def test_game_core_limits() -> None:
    pure = {"s": [2], "u": [["1", "2"]], "p": [1]}
    assert specs.get("Q.game_pure_nash").decode(pure)["N"] == 1  # type: ignore[attr-defined]
    six = {"s": [1] * 6, "u": [["0"]] * 6, "p": [0] * 6}
    assert specs.get("Q.game_pure_nash").decode(six)["P"] == 1  # type: ignore[attr-defined]
    for s in ([], [1] * 7, "x", None):
        refused("Q.game_no_pure_nash", {"s": s, "u": [["0"]]}, "s must be a list of 1 to 6 strategy counts")
    big = {"s": [4096], "u": [["0"] * 4096]}
    assert specs.get("Q.game_no_pure_nash").decode(big)["P"] == 4096  # type: ignore[attr-defined]
    sq = {"s": [64, 64], "u": [["0"] * 4096] * 2}
    assert specs.get("Q.game_no_pure_nash").decode(sq)["P"] == 4096  # type: ignore[attr-defined]
    refused("Q.game_no_pure_nash", {"s": [4097], "u": [["0"]]},
            "a strategy count must be an integer in [1, 4097), got 4097")
    refused("Q.game_no_pure_nash", {"s": [0], "u": [[]]}, "a strategy count must be an integer in [1, 4097), got 0")
    refused("Q.game_no_pure_nash", {"s": [True], "u": [["0"]]},
            "a strategy count must be an integer in [1, 4097), got True")
    refused("Q.game_no_pure_nash", {"s": ["2"], "u": [["0"]]},
            "a strategy count must be an integer in [1, 4097), got '2'")
    refused("Q.game_no_pure_nash", {"s": [64, 65], "u": [["0"]]},
            "the game has 4160 profiles; at most 4096 are allowed")


def test_profiles_players_and_mixtures() -> None:
    d = data("game_pure_nash")
    for p, msg in (([0], "p must list one strategy per player"), ("x", "p must list one strategy per player"),
                   ([0, 2], "p[1] must be an integer in [0, 2), got 2"), ([-1, 0], "p[0] must be an integer in [0, 2), got -1"),
                   ([0, False], "p[1] must be an integer in [0, 2), got False")):
        refused("Q.game_pure_nash", {**d, "p": p}, msg)
    pd = data("game_pareto_dominated")
    refused("Q.game_pareto_dominated", {**pd, "q": [0]}, "q must list one strategy per player")
    refused("Q.game_pareto_dominated", {**pd, "q": [0, 3]}, "q[1] must be an integer in [0, 2), got 3")
    dm = data("game_dominated")
    refused("Q.game_dominated", {**dm, "i": 2}, "i must be an integer in [0, 2), got 2")
    refused("Q.game_dominated", {**dm, "a": 2}, "a must be an integer in [0, 2), got 2")
    ud = data("game_undominated")
    refused("Q.game_undominated", {**ud, "i": -1}, "i must be an integer in [0, 2), got -1")
    mx = data("game_mixed_nash")
    for sg in ([["1/2", "1/2"]], "x"):
        refused("Q.game_mixed_nash", {**mx, "sigma": sg}, "sigma must give one probability list per player")
    refused("Q.game_mixed_nash", {**mx, "sigma": [["1"], ["1/2", "1/2"]]}, "expected length 2, got 1")
    ep = data("game_eps_nash")
    refused("Q.game_eps_nash", {**ep, "eps": "-1/4"}, "eps must be >= 0")
    assert specs.get("Q.game_eps_nash").decode({**ep, "eps": "0"})["eps"] == 0  # type: ignore[attr-defined]
    zs = data("game_zero_sum_value")
    refused("Q.game_zero_sum_value", {**zs, "s": [2], "u": [zs["u"][0][:2]]},
            "a zero-sum value certificate needs exactly two players")
    refused("Q.game_zero_sum_value", {"s": [1, 1, 1], "u": [["0"]] * 3, "sigma": [["1"]] * 3, "v": "0"},
            "a zero-sum value certificate needs exactly two players")


def test_interval_and_abstain_shapes() -> None:
    ib = data("game_interval_abstain")
    refused("Q.game_interval_abstain", {**ib, "u_no": ib["u_no"][:1]}, "expected 2 rows, got 1")
    refused("Q.game_interval_abstain", {**ib, "u_yes": [r[:3] for r in ib["u_yes"]]}, "expected 4 columns")
    ia = data("game_interval_accept")
    refused("Q.game_interval_accept", {**ia, "hi": [r[:3] for r in ia["hi"]]}, "expected 4 columns")
    refused("Q.game_interval_accept", {**ia, "hi": ia["hi"][:1]}, "expected 2 rows, got 1")


# ---------------------------------------------------------------- literal helpers

def test_literal_helpers() -> None:
    assert specs.lq(F(3)) == "3" and specs.lq(F(-3, 2)) == "(-3/2 : ℚ)" and specs.lq(F(0)) == "0"
    assert specs.lqi((F(1, 2), F(-1))) == "QI.mk (1/2) (-1)"
    assert specs.lvec([F(1), F(-1)], specs.lq) == "![1, (-1 : ℚ)]"
    assert specs.lvec([], specs.lq) == "![]"
    assert specs.lmat([], specs.lq, 0) == "Matrix.of ![]"
    assert specs.lmat([[]], specs.lq, 0) == "Matrix.of ![![]]"
    assert specs.lmat([[], [F(1)]], specs.lq, 1) == "Matrix.of ![![], ![1]]"
    assert specs.mtype(2, 3, "ℚ") == "Matrix (Fin 2) (Fin 3) ℚ"
    assert specs.zlit(0) == "(.ofNat 0)" and specs.zlit(5) == "(.ofNat 5)"
    assert specs.zlit(-1) == "(.negSucc 0)" and specs.zlit(-7) == "(.negSucc 6)"
    assert specs.zrows("X", [[1, -2], [0, 3]]) == [
        "def X_0 : List ℤ := [(.ofNat 1), (.negSucc 1)]", "def X_1 : List ℤ := [(.ofNat 0), (.ofNat 3)]",
        "def X : List (List ℤ) := [X_0, X_1]"]
    assert specs.zrows("Y", []) == ["def Y : List (List ℤ) := []"]
    assert specs.clear_den([[F(1, 2), F(1, 3)], [F(2), F(-5, 6)]]) == ([[3, 2], [12, -5]], 6)
    assert specs.clear_den([]) == ([], 1)
    assert specs.clear_den([[F(4)]]) == ([[4]], 1)


def test_rows_mul_and_band_proof() -> None:
    assert specs.rows_mul(2, "Az", "Bt", 6) == [
        "theorem row_0 : rowMul Bt 1 (6) Az_0 (idRow 2 0) = true := by decide +kernel",
        "theorem row_1 : rowMul Bt 1 (6) Az_1 (idRow 2 1) = true := by decide +kernel",
        "theorem rows : RowsMul Bt 1 (6) Az (idL 2) := (.cons row_0 (.cons row_1 .nil))"]
    assert specs.rows_mul(0, "Az", "Bt", 1) == ["theorem rows : RowsMul Bt 1 (1) Az (idL 0) := .nil"]
    assert specs.band_proof("L", "U", "A", 3, 2) == (
        "theorem band0 : mulRows L U A 0 2 = true := by\n  decide +kernel\n\n"
        "theorem band1 : mulRows L U A 2 3 = true := by\n  decide +kernel\n\n"
        "theorem bands : mulRows L U A 0 3 = true :=\n  mulRows_trans band0 (band1)")
    assert specs.band_proof("B", "A", "1", 2, 0) == specs.band_proof("B", "A", "1", 2, 1)
    assert specs.band_proof("B", "A", "1", 1, 5) == (
        "theorem band0 : mulRows B A 1 0 1 = true := by\n  decide +kernel\n\n"
        "theorem bands : mulRows B A 1 0 1 = true :=\n  band0")
    three = specs.band_proof("X", "Y", "Z", 3, 1)
    assert three.endswith("mulRows_trans band0 (mulRows_trans band1 (band2))")


def test_game_literal_helpers() -> None:
    assert PRIV._lnat(3) == "3"
    assert PRIV._llist([F(1), F(-1, 2)]) == "[1, (-1/2 : ℚ)]"
    assert PRIV._prof_def("q", [1, 0]) == ("def q : Custodes.Games.Profile 2 s := Custodes.Games.mkProfile s "
                                           "![1, 0] (by decide)")
    assert PRIV._player_defs(1, 2, 3) == ["def i : Fin 3 := ⟨1, by decide⟩", "def a : Fin (s i) := ⟨2, by decide⟩"]
    assert PRIV._enc_vec([F(1, 2), F(-3)]) == ["1/2", "-3"]
    assert PRIV._enc_game([2, 1], [[F(1), F(2)], [F(-1), F(0)]]) == {"s": [2, 1], "u": [["1", "2"], ["-1", "0"]]}
    assert PRIV._enc_interval([1], [[F(0)]], [[F(1, 2)]], [0]) == {"s": [1], "lo": [["0"]], "hi": [["1/2"]],
                                                                  "p": [0]}
    assert PRIV._enc_mat([[F(1, 2)], [F(-1)]]) == [["1/2"], ["-1"]]


def test_is_mixed() -> None:
    h = F(1, 2)
    assert PRIV._is_mixed([2, 1], [[h, h], [F(1)]])
    assert not PRIV._is_mixed([2, 1], [[h, h]])                      # one list short
    assert not PRIV._is_mixed([2, 1], [[h, h], [F(1)], [F(1)]])      # one list too many
    assert not PRIV._is_mixed([2, 1], [[F(1)], [F(1)]])              # wrong length for player 0
    assert not PRIV._is_mixed([2, 1], [[F(3, 2), -h], [F(1)]])       # negative entry
    assert not PRIV._is_mixed([2, 1], [[h, F(1, 4)], [F(1)]])        # does not sum to 1
    assert PRIV._is_mixed([2, 1], [[F(0), F(1)], [F(1)]])            # zero entries allowed
    assert PRIV._is_mixed([], [])


def test_lp_solved_and_verdict_helpers() -> None:
    lo = dec("lp_optimal")
    res = PRIV._lp_solved(lo["A"], lo["b"], lo["c"], "optimal")
    assert res == ("optimal", lo["x"], lo["y"], lo["v"])
    with pytest.raises(SchemaError, match=r"^the program is optimal, not unbounded$"):
        PRIV._lp_solved(lo["A"], lo["b"], lo["c"], "unbounded")
    ib = dec("game_interval_abstain")
    uy, un = PRIV._verdict(ib["s"], ib["lo"], ib["hi"], ib["p"], "abstain")
    assert (uy, un) == (ib["u_yes"], ib["u_no"])
    ia = dec("game_interval_accept")
    assert PRIV._verdict(ia["s"], ia["lo"], ia["hi"], ia["p"], "accept") == (None, None)
    lo_eq = [r[:] for r in ia["lo"]]
    assert PRIV._verdict(ia["s"], lo_eq, lo_eq, ia["p"], "accept")[0] is None   # lo == hi is a non-empty box


def test_profile_names_in_refusals() -> None:
    for name in ("game_interval_accept", "game_interval_reject", "game_interval_abstain"):
        d = data(name)
        refused(B[name]["spec_id"], {**d, "p": [0, 2]}, "p[1] must be an integer in [0, 2), got 2")
    pd = data("game_pareto_dominated")
    refused("Q.game_pareto_dominated", {**pd, "p": [2, 0]}, "p[0] must be an integer in [0, 2), got 2")
    refused("Q.game_pareto_dominated", {**pd, "p": [0]}, "p must list one strategy per player")


def test_abstain_producer_needs_both_witness_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    ib = dec("game_interval_abstain")
    monkeypatch.setattr(games, "interval_verdict", _interval_verdict(("abstain", ib["u_yes"], None)))
    with pytest.raises(AssertionError):
        specs.QGameIntervalAbstain.produce(ib["s"], ib["lo"], ib["hi"], ib["p"])
    monkeypatch.setattr(games, "interval_verdict", _interval_verdict(("abstain", None, ib["u_no"])))
    with pytest.raises(AssertionError):
        specs.QGameIntervalAbstain.produce(ib["s"], ib["lo"], ib["hi"], ib["p"])


def test_infeasibility_producer_asks_a_pure_feasibility_question(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[F]] = []
    real = lp.solve

    def spy(A: list[list[F]], b: list[F], c: list[F]) -> object:
        seen.append(list(c))
        return real(A, b, c)

    monkeypatch.setattr(lp, "solve", spy)
    li = dec("lp_infeasible")
    specs.QLpInfeasible.produce(li["A"], li["b"])
    assert seen == [[F(0)] * len(li["A"][0])]
