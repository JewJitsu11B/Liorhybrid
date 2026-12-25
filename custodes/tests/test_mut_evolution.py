"""Mutation-killing tests for custodes_cert/evolution.py and custodes_cert/specs_evolution.py (step 4c of v0.1.9).

In-process only and without a read of a file, so tools/mutmut_run.sh can stage this file. The producers are pinned at their
boundaries (a tie against x, a tie against y, a pivot of 0, a direction that leaves the mixtures at once), the decoder at
every limit and with its exact words."""
from __future__ import annotations

import sys
from collections.abc import Sequence
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import evolution, specs, specs_evolution  # noqa: E402
from custodes_cert.evolution import Loop, Refuted, Stable, Undecided  # noqa: E402
from custodes_cert.schema import SchemaError  # noqa: E402
from custodes_cert.specs_evolution import QGameEss, QGameNoPotential, QGameNotEss, QGamePotential  # noqa: E402

Mat = list[list[F]]


def m(*rows: str) -> Mat:
    return [[F(t) for t in r.split()] for r in rows]


def v(text: str) -> list[F]:
    return [F(t) for t in text.split()]


HAWK_DOVE = m("-1 2", "0 1")
RPS = m("0 -1 1", "1 0 -1", "-1 1 0")
WIN_COUNTS_MORE = m("0 -1 2", "2 0 -1", "-1 2 0")
OUTSIDE = m("0 0 0", "0 -1 -2", "0 -2 -1")
STAG = m("4 0 3 3", "4 3 0 3")
PENNIES = m("1 -1 -1 1", "-1 1 1 -1")
THREE = m("-6 -4 -4 -2 -3 -6 -6 -9", "-6 -4 -3 -6 -4 -2 -6 -9", "-6 -3 -4 -6 -4 -6 -2 -9")
UNDECIDED = "x is a best reply, the tangent matrix is not positive definite"


# ------------------------------------------------------------------------------------------- stability

def test_mixtures_and_payoffs() -> None:
    assert [evolution.is_dist(v(t)) for t in ("1/2 1/2", "0 1", "1")] == [True] * 3
    assert [evolution.is_dist(v(t)) for t in ("-1 2", "1/2 1/3", "1 1")] == [False] * 3
    assert evolution.replies(m("1 2", "3 5"), v("1 10")) == [21, 53]
    assert evolution.earn(m("1 2", "3 5"), v("1 10"), v("100 1000")) == 2100 + 10 * 5300
    for wrong in (lambda: evolution.replies(HAWK_DOVE, v("1")), lambda: evolution.earn(HAWK_DOVE, v("1"), v("1 0")),
                  lambda: evolution.moved(v("1 0"), v("1"))):
        with pytest.raises(ValueError, match="zip"):
            wrong()


def test_refutes_at_each_tie() -> None:
    x = v("1 0")
    assert evolution.refutes(m("0 9", "1 0"), x, v("0 1"))              # more against x: nothing else is asked
    assert not evolution.refutes(m("1 0", "0 9"), x, v("0 1"))          # less against x
    assert evolution.refutes(m("1 2", "1 2"), x, v("0 1"))              # a tie, and a tie against y
    assert evolution.refutes(m("1 2", "1 3"), x, v("0 1"))
    assert not evolution.refutes(m("1 2", "1 1"), x, v("0 1"))


def test_tangent_and_factors() -> None:
    A = m("1 2 4", "8 16 32", "64 128 256")
    # minus the symmetric part of A[i][j] - A[i][o] - A[o][j] + A[o][o]
    assert evolution.tangent(A, [0, 1, 2]) == m("-7 -42", "-42 -189")
    assert evolution.tangent(A, [2, 0]) == m("-189") and evolution.tangent(A, [1]) == []
    assert evolution.factor(m("4 2 6", "2 5 5", "6 5 19")) == (m("1 0 0", "1/2 1 0", "3/2 1/2 1"), v("4 4 9"))
    assert evolution.factor([]) == ([], [])


def test_the_left_factor_is_triangular_whatever_stands_above_the_diagonal() -> None:
    """factor reads the entries on and below the diagonal; the two above, 5 and 7, change nothing."""
    assert evolution.factor(m("1 5 0", "0 1 7", "0 0 1")) == evolution.factor(m("1 0 0", "0 1 0", "0 0 1"))
    assert evolution.factor(m("4 9 9", "2 5 9", "6 5 19")) == (m("1 0 0", "1/2 1 0", "3/2 1/2 1"), v("4 4 9"))


@pytest.mark.parametrize("M,w", [
    (m("0"), "1"), (m("-1"), "1"), (m("1 1", "1 1"), "-1 1"), (m("1 2", "2 1"), "-2 1"), (m("0 5", "5 1"), "1 0"),
    (m("1 1 0", "1 1 0", "0 0 1"), "-1 1 0"), (m("4 2 6", "2 5 5", "6 5 9"), "-5/4 -1/2 1")])
def test_a_bad_direction(M: Mat, w: str) -> None:
    got = evolution.factor(M)
    assert got == v(w) and evolution.earn(M, v(w), v(w)) <= 0


def test_moves_stay_mixtures() -> None:
    assert evolution.moved(v("1/2 1/2 0"), v("-1 0 1")) == v("0 1/2 1/2")
    assert evolution.moved(v("1/2 1/2 0"), v("1 0 -1")) == v("1/2 1/2 0")
    assert evolution.moved(v("1/2 1/2"), v("-1/4 1/4")) == v("1/4 3/4")         # at most the whole way
    assert evolution.moved(v("1/2 1/2"), v("-2 2")) == v("0 1")
    assert evolution.moved(v("1/4 1/4 1/2"), v("-1 -1/2 3/2")) == v("0 1/8 7/8")
    assert evolution.pure(3, 1) == v("0 1 0")


@pytest.mark.parametrize("A,x,said", [
    (HAWK_DOVE, "1/2 1/2", Stable([0, 1], m("1"), v("2"))),
    (m("3 0", "5 1"), "0 1", Stable([1], [], [])),
    (m("1 2", "1 0"), "1 0", Stable([0, 1], m("1"), v("2"))),
    (WIN_COUNTS_MORE, "1/3 1/3 1/3", Stable([0, 1, 2], m("1 0", "1/2 1"), v("1 3/4"))),
    (m("5"), "1", Stable([0], [], [])),
    (RPS, "1/3 1/3 1/3", Refuted(v("1 0 0"))),
    (HAWK_DOVE, "1 0", Refuted(v("0 1"))),
    (m("0 9 9", "1 9 9", "3 9 9"), "1 0 0", Refuted(v("0 0 1"))),                       # the best one enters
    (m("2 0", "0 1"), "1/3 2/3", Refuted(v("1 0"))),
    (m("0 0 0", "0 -9 0", "0 0 1"), "1 0 0", Refuted(v("0 0 1"))),                      # a pure one, not the first
    (m("-1 1 1", "0 0 0", "0 0 0"), "1/2 1/2 0", Refuted(v("1/2 0 1/2"))),              # no pure one enters
    (m("0 0 0", "2 -1 1", "0 0 0"), "0 1/2 1/2", Refuted(v("5/12 7/12 0"))),            # only the way back enters
    (m("0 0 0 0", "1 -1 2 2", "0 0 -2 0", "-1 1 2 0"), "1/2 1/2 0 0", Refuted(v("0 2/3 1/6 1/6"))),
    (OUTSIDE, "1 0 0", Undecided(UNDECIDED)),
])
def test_the_three_answers(A: Mat, x: str, said: object) -> None:
    got = evolution.stability(A, v(x))
    assert got == said and type(got) is type(said)


# ------------------------------------------------------------------------------------------- potentials

def test_gains() -> None:
    assert evolution.gain([2, 2], m("1 10 100 1000", "0 7 0 0"), (0, 1), 0, 1) == 990
    assert evolution.gain([2, 2], m("1 10 100 1000", "0 7 0 0"), (0, 1), 1, 0) == -7


def test_potential() -> None:
    assert evolution.potential([2, 2], STAG) == v("0 -1 -1 2")
    assert evolution.potential([2, 2], STAG, F(5)) == v("5 4 4 7")
    assert evolution.potential([2, 2, 2], THREE, F(-12)) == v("-12 -9 -9 -11 -9 -11 -11 -18")
    assert evolution.potential([3, 2], m("0 0 1 1 5 5", "0 2 0 2 0 2")) == v("0 2 1 3 5 7")
    assert evolution.potential([2, 2], PENNIES) is None and evolution.potential([1], m("9")) == v("0")
    assert evolution.is_potential([2, 2], STAG, v("1 0 0 3"))
    assert not evolution.is_potential([2, 2], STAG, v("1 0 0 2")) and not evolution.is_potential([2, 2], STAG, v("0 0 0 0"))


def test_loops() -> None:
    assert evolution.loop_sum([2, 2], PENNIES, Loop([0, 0], 0, 1, 1, 1)) == -8
    assert evolution.loop_sum([2, 2], PENNIES, Loop([0, 1], 0, 1, 1, 0)) == 8
    assert evolution.loop_sum([2, 2], PENNIES, Loop([0, 0], 0, 1, 1, 0)) == 0
    assert evolution.loop_sum([2, 2], PENNIES, Loop([0, 0], 0, 1, 0, 1)) == 0
    # each of the four changes has a gain of its own
    assert evolution.loop_sum([2, 2], m("1 10 100 1000", "2 20 200 2000"), Loop([0, 0], 0, 1, 1, 1)) == 99 + 1800 - 990 - 18
    assert evolution.bad_loop([2, 2], PENNIES) == Loop([0, 0], 0, 1, 1, 1)
    assert evolution.bad_loop([2, 2], STAG) is None
    # player 0 has one strategy, players 1 and 2 play matching pennies
    assert evolution.bad_loop([1, 2, 2], [v("0 0 0 0"), *PENNIES]) == Loop([0, 0, 0], 1, 1, 2, 1)
    # a loop that starts elsewhere does not count, and strategies 0 and 1 of both players are fine, the third ones are not
    assert evolution.bad_loop([3, 3], m("0 0 0 0 0 0 0 0 1", "0 0 0 0 0 0 0 0 0")) == Loop([0, 0], 0, 2, 1, 2)


# ------------------------------------------------------------------------------------------- the specs

Json = dict[str, object]
ESS: Json = {"A": [["0", "-1", "2"], ["2", "0", "-1"], ["-1", "2", "0"]], "x": ["1/3", "1/3", "1/3"], "B": [0, 1, 2],
             "L": [["1", "0"], ["1/2", "1"]], "dv": ["1", "3/4"]}
NOT_ESS: Json = {"A": [["-1", "2"], ["0", "1"]], "x": ["1", "0"], "y": ["0", "1"]}
POTENTIAL: Json = {"s": [2, 2], "u": [["4", "0", "3", "3"], ["4", "3", "0", "3"]], "pot": ["0", "-1", "-1", "2"], "p": [1, 1]}
NO_POTENTIAL: Json = {"s": [2, 2], "u": [["1", "-1", "-1", "1"], ["-1", "1", "1", "-1"]], "p": [0, 0], "i": 0, "a": 1, "j": 1,
                      "b": 1}
DATA = {"Q.game_ess": ESS, "Q.game_not_ess": NOT_ESS, "Q.game_potential": POTENTIAL, "Q.game_no_potential": NO_POTENTIAL}


def test_produce() -> None:
    assert QGameEss.produce(WIN_COUNTS_MORE, v("1/3 1/3 1/3")) == ESS
    assert QGameNotEss.produce(HAWK_DOVE, v("1 0")) == NOT_ESS
    assert QGameNotEss.produce(HAWK_DOVE, v("1 0"), v("1/2 1/2")) == {**NOT_ESS, "y": ["1/2", "1/2"]}
    assert QGamePotential.produce([2, 2], STAG) == POTENTIAL
    assert QGamePotential.produce([2, 2], STAG, F(1, 2)) == {**POTENTIAL, "pot": ["1/2", "-1/2", "-1/2", "5/2"]}
    assert QGamePotential.produce([2, 2, 2], THREE)["p"] == [0, 0, 1]           # the first of three maximizers
    assert QGameNoPotential.produce([2, 2], PENNIES) == NO_POTENTIAL


SQUARE = "A must be a square table with 1 to 16 rows"


@pytest.mark.parametrize("A,x,said", [
    (RPS, "1/3 1/3 1/3", "not stable: the mixture 1, 0, 0 can enter"), (OUTSIDE, "1 0 0", f"undecided: {UNDECIDED}"),
    ([], "1", SQUARE), (m("1 0"), "1", SQUARE), (m("1 0", "1"), "1 0", SQUARE), (m(*["0 " * 17] * 17), "1" + " 0" * 16, SQUARE),
    (HAWK_DOVE, "1", "x is not a mixture of the 2 strategies"), (HAWK_DOVE, "1 1", "x is not a mixture of the 2 strategies"),
    (HAWK_DOVE, "2 -1", "x is not a mixture of the 2 strategies")])
def test_no_certificate_of_stability(A: Mat, x: str, said: str) -> None:
    with pytest.raises(SchemaError) as e:
        QGameEss.produce(A, v(x))
    assert str(e.value) == said


@pytest.mark.parametrize("A,x,y,said", [
    (HAWK_DOVE, "1/2 1/2", None, "x is stable"), (OUTSIDE, "1 0 0", None, f"undecided: {UNDECIDED}"),
    (HAWK_DOVE, "1 1", None, "x is not a mixture of the 2 strategies"),
    (HAWK_DOVE, "1 1", "1 0", "x is not a mixture of the 2 strategies"),
    (HAWK_DOVE, "1 0", "1 1", "y is not a mixture of the 2 strategies"),
    (HAWK_DOVE, "1/2 1/2", "1 0", "y does not show that x is not stable"),
    (RPS, "1 0 0", "1 0 0", "y does not show that x is not stable")])
def test_no_certificate_of_the_contrary(A: Mat, x: str, y: str | None, said: str) -> None:
    with pytest.raises(SchemaError) as e:
        QGameNotEss.produce(A, v(x), None if y is None else v(y))
    assert str(e.value) == said


@pytest.mark.parametrize("n", [1, specs_evolution.MAX_STRATEGIES])
def test_the_producers_take_the_smallest_and_the_largest_table(n: int) -> None:
    """The first strategy earns 1 against itself, everything else 0. One strategy alone is stable, since no other mixture is there."""
    A = [[F(int(i == j == 0)) for j in range(n)] for i in range(n)]
    first = [F(int(i == 0)) for i in range(n)]
    assert QGameEss.produce(A, first) == {"A": [[str(t) for t in r] for r in A], "x": [str(t) for t in first], "B": [0], "L": [], "dv": []}


def test_the_producers_refuse_a_table_beyond_the_limits() -> None:
    n = specs_evolution.MAX_STRATEGIES + 1
    for A, x in (([], []), ([[F(0)] * n for _ in range(n)], [F(1), *[F(0)] * (n - 1)])):
        with pytest.raises(SchemaError, match="^A must be a square table with 1 to 16 rows$"):
            QGameEss.produce(A, x)


def test_no_certificate_about_a_potential() -> None:
    with pytest.raises(SchemaError) as e:
        QGamePotential.produce([2, 2], PENNIES)
    assert str(e.value) == "the game has no exact potential"
    with pytest.raises(SchemaError) as e:
        QGameNoPotential.produce([2, 2], STAG)
    assert str(e.value) == "every loop of two players' changes closes: the game has an exact potential"


REAL = "(fun a => (x a : ℝ))"
STABLE = f"Custodes.Games.IsESS (A.map (Rat.cast : ℚ → ℝ)) {REAL}"


def game(table: str) -> str:
    """The payoffs as written, the kernel's test of their form, and the function built from both."""
    return (f"def u_t : Fin 2 → List ℚ := {table}\n"
            "theorem u_ok : Custodes.Games.payoffsOK s u_t = true := by decide +kernel\n"
            "def u : Fin 2 → Custodes.Games.Profile 2 s → ℚ := Custodes.Games.payoffsOf s u_t u_ok\n")


TEXTS = {
    "Q.game_ess": (
        "def A : Matrix (Fin 3) (Fin 3) ℚ := Matrix.of ![![0, (-1 : ℚ), 2], ![2, 0, (-1 : ℚ)], ![(-1 : ℚ), 2, 0]]\n"
        "def x : Fin 3 → ℚ := ![1/3, 1/3, 1/3]\ndef o : Fin 3 := ⟨0, by decide⟩\n"
        "def r : Fin 2 → Fin 3 := ![⟨1, by decide⟩, ⟨2, by decide⟩]\n"
        "def L : Matrix (Fin 2) (Fin 2) ℚ := Matrix.of ![![1, 0], ![1/2, 1]]\ndef dv : Fin 2 → ℚ := ![1, 3/4]\n\n"
        "theorem cert : Custodes.Games.checkESS A x o r L dv = true := by decide +kernel\n\n"
        f"theorem result : {STABLE} :=\n  Custodes.Games.checkESS_sound cert\n"),
    "Q.game_not_ess": (
        "def A : Matrix (Fin 2) (Fin 2) ℚ := Matrix.of ![![(-1 : ℚ), 2], ![0, 1]]\ndef x : Fin 2 → ℚ := ![1, 0]\n"
        "def y : Fin 2 → ℚ := ![0, 1]\n\n"
        "theorem cert : Custodes.Games.checkNotESS A x y = true := by decide +kernel\n\n"
        f"theorem result : Custodes.Games.IsDist {REAL} ∧ ¬ {STABLE} :=\n  Custodes.Games.checkNotESS_sound cert\n"),
    "Q.game_potential": (
        f"def s : Fin 2 → ℕ := ![2, 2]\n{game('![[4, 0, 3, 3], [4, 3, 0, 3]]')}"
        "def pot_t : List ℚ := [0, (-1 : ℚ), (-1 : ℚ), 2]\n"
        "theorem pot_ok : Custodes.Games.cellsOK s pot_t = true := by decide +kernel\n"
        "def pot : Custodes.Games.Profile 2 s → ℚ := Custodes.Games.cellsOf s pot_t pot_ok\n"
        "def p : Custodes.Games.Profile 2 s := Custodes.Games.mkProfile s ![1, 1] (by decide)\n\n"
        "theorem cert : Custodes.Games.checkPotential u pot p = true := by decide +kernel\n\n"
        "theorem result : Custodes.Games.IsExactPotential u pot ∧ (∀ q, pot q ≤ pot p) ∧ Custodes.Games.IsPureNash u p :=\n"
        "  Custodes.Games.checkPotential_sound cert\n"),
    "Q.game_no_potential": (
        f"def s : Fin 2 → ℕ := ![2, 3]\n{game('![[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]')}"
        "def p : Custodes.Games.Profile 2 s := Custodes.Games.mkProfile s ![0, 1] (by decide)\n"
        "def i : Fin 2 := ⟨1, by decide⟩\ndef a : Fin (s i) := ⟨2, by decide⟩\n"
        "def j : Fin 2 := ⟨0, by decide⟩\ndef b : Fin (s j) := ⟨1, by decide⟩\n\n"
        "theorem cert : Custodes.Games.checkNoPotential u p i a j b = true := by decide +kernel\n\n"
        "theorem result : ¬ ∃ P : Custodes.Games.Profile 2 s → ℝ, Custodes.Games.IsExactPotential (Custodes.Games.ru u) P :=\n"
        "  Custodes.Games.checkNoPotential_sound cert\n")}
UNEVEN: Json = {"s": [2, 3], "u": [["1", *["0"] * 5], ["0"] * 6], "p": [0, 1], "i": 1, "a": 2, "j": 0, "b": 1}


@pytest.mark.parametrize("spec_id", DATA)
def test_the_text_for_lean(spec_id: str) -> None:
    data = UNEVEN if spec_id == "Q.game_no_potential" else DATA[spec_id]
    assert specs.get(spec_id).render(data, None, "auto") == TEXTS[spec_id]


def test_the_text_with_one_best_reply() -> None:
    data: Json = {"A": [["3", "0"], ["5", "1"]], "x": ["0", "1"], "B": [1], "L": [], "dv": []}
    text = specs.get("Q.game_ess").render(data, None, "auto")
    assert ("def o : Fin 2 := ⟨1, by decide⟩\ndef r : Fin 0 → Fin 2 := ![]\ndef L : Matrix (Fin 0) (Fin 0) ℚ := Matrix.of ![]\n"
            "def dv : Fin 0 → ℚ := ![]\n") in text


def test_the_kinds_are_registered() -> None:
    classes = {"Q.game_ess": QGameEss, "Q.game_not_ess": QGameNotEss, "Q.game_potential": QGamePotential,
               "Q.game_no_potential": QGameNoPotential}
    assert list(specs_evolution.SPECS) == list(specs_evolution.PRODUCERS) == list(classes)
    for spec_id, cls in classes.items():
        assert type(specs.get(spec_id)) is cls and specs.get(spec_id).field == "Q"
        assert specs.PRODUCERS[spec_id] is getattr(cls, "produce")


def refusal(spec_id: str, change: Json) -> str | None:
    try:
        specs.get(spec_id).render({**DATA[spec_id], **change}, None, "auto")
    except SchemaError as e:
        return str(e)
    return None


def cube(n: int, best: Sequence[int] = (0,)) -> Json:
    """A game of n strategies in which nothing is won, and the first one as x."""
    k = len(best) - 1
    return {"A": [["0"] * n] * n, "x": ["1", *["0"] * (n - 1)], "B": list(best), "L": [["0"] * k] * k, "dv": ["0"] * k}


def flat(s: list[int], cells: int) -> Json:
    return {"s": s, "u": [["0"] * cells] * len(s), "p": [0] * len(s)}


@pytest.mark.parametrize("spec_id,change", [
    ("Q.game_ess", {}), ("Q.game_ess", cube(1)), ("Q.game_ess", cube(16)), ("Q.game_ess", cube(16, range(16))),
    ("Q.game_ess", cube(3, (2,))), ("Q.game_ess", {"x": ["-1", "7", "0"], "dv": ["0", "-1"]}),     # wrong values, right form
    ("Q.game_not_ess", {}), ("Q.game_not_ess", {"A": [["0"]], "x": ["5"], "y": ["-5"]}),
    ("Q.game_potential", {}), ("Q.game_potential", {**flat([1], 1), "pot": ["1/3"]}),
    ("Q.game_potential", {**flat([2] * 6, 64), "pot": ["0"] * 64}), ("Q.game_potential", {"p": [0, 0]}),
    ("Q.game_no_potential", {}), ("Q.game_no_potential", {"i": 1, "a": 0, "j": 0, "b": 0}),
    ("Q.game_no_potential", {**flat([4096], 4096), "i": 0, "a": 4095, "j": 0, "b": 0})])
def test_the_limits_are_accepted(spec_id: str, change: Json) -> None:
    assert refusal(spec_id, change) is None


KEYS = {"Q.game_ess": "A, x, B, L, dv", "Q.game_not_ess": "A, x, y", "Q.game_potential": "s, u, pot, p",
        "Q.game_no_potential": "s, u, p, i, a, j, b"}


@pytest.mark.parametrize("spec_id", DATA)
def test_the_keys_are_exactly_the_stated_ones(spec_id: str) -> None:
    said = f"the data keys must be exactly {KEYS[spec_id]}"
    assert refusal(spec_id, {"note": 1}) == f"{spec_id}: unknown data key 'note'; {said}"
    for key in KEYS[spec_id].split(", "):
        with pytest.raises(SchemaError) as e:
            specs.get(spec_id).render({k: w for k, w in DATA[spec_id].items() if k != key}, None, "auto")
        assert str(e.value) == f"{spec_id}: missing data key {key!r}; {said}"


ROWS = "A must have 1 to 16 rows"
REFUSED: list[tuple[str, Json, str]] = [
    ("Q.game_ess", {"A": []}, ROWS), ("Q.game_ess", {"A": "0"}, ROWS), ("Q.game_ess", {"A": 0}, ROWS), ("Q.game_ess", cube(17), ROWS),
    ("Q.game_ess", {"A": [["0", "1", "2"], ["0", "1"], ["0", "1", "2"]]}, "A must be 3 rows of 3 entries"),
    ("Q.game_ess", {"A": [["0", "1", "2"], "012", ["0", "1", "2"]]}, "A must be 3 rows of 3 entries"),
    ("Q.game_ess", {"A": [["0", "1"], ["0", "1"], ["0", "1"]]}, "A must be 3 rows of 3 entries"),
    ("Q.game_ess", {"x": ["1", "0"]}, "x must be a list of 3 entries"),
    ("Q.game_ess", {"x": "100"}, "x must be a list of 3 entries"),
    ("Q.game_ess", {"x": ["1/3", "2/6", "1/3"]}, "rational not in lowest terms / canonical form: '2/6'"),
    ("Q.game_ess", {"B": []}, "B must be a list of at least one strategy"),
    ("Q.game_ess", {"B": 0}, "B must be a list of at least one strategy"),
    ("Q.game_ess", {"B": [0, 1, 3]}, "B[2] must be an integer in [0, 3), got 3"),
    ("Q.game_ess", {"B": [-1, 1, 2]}, "B[0] must be an integer in [0, 3), got -1"),
    ("Q.game_ess", {"B": [0, 2, 1]}, "B must be strictly increasing, got [0, 2, 1]"),
    ("Q.game_ess", {"B": [0, 1, 1]}, "B must be strictly increasing, got [0, 1, 1]"),
    ("Q.game_ess", {"B": [0, 1]}, "L must be 1 rows of 1 entries"),
    ("Q.game_ess", {"L": "10"}, "L must be 2 rows of 2 entries"),
    ("Q.game_ess", {"L": [["1", "0"]]}, "L must be 2 rows of 2 entries"),
    ("Q.game_ess", {"dv": ["1"]}, "dv must be a list of 2 entries"),
    ("Q.game_not_ess", {"y": ["1"]}, "y must be a list of 2 entries"),
    ("Q.game_not_ess", {"x": ["1", "0", "0"]}, "x must be a list of 2 entries"),
    ("Q.game_not_ess", {"A": [["0"]]}, "x must be a list of 1 entries"),
    ("Q.game_potential", {"pot": ["0"] * 5}, "pot must be a list of 4 entries"),
    ("Q.game_potential", {"p": [1, 2]}, "p[1] must be an integer in [0, 2), got 2"),
    ("Q.game_potential", {"s": [2, 3]}, "expected 6 columns"),
    ("Q.game_no_potential", {"p": [2, 0]}, "p[0] must be an integer in [0, 2), got 2"),
    ("Q.game_no_potential", {"i": 2}, "i must be an integer in [0, 2), got 2"),
    ("Q.game_no_potential", {"i": -1}, "i must be an integer in [0, 2), got -1"),
    ("Q.game_no_potential", {"j": 2}, "j must be an integer in [0, 2), got 2"),
    ("Q.game_no_potential", {"j": -1}, "j must be an integer in [0, 2), got -1"),
    ("Q.game_no_potential", {**UNEVEN, "a": 3}, "a must be an integer in [0, 3), got 3"),
    ("Q.game_no_potential", {**UNEVEN, "a": -1}, "a must be an integer in [0, 3), got -1"),
    ("Q.game_no_potential", {**UNEVEN, "b": 2}, "b must be an integer in [0, 2), got 2"),
    ("Q.game_no_potential", {**UNEVEN, "b": -1}, "b must be an integer in [0, 2), got -1"),
]


@pytest.mark.parametrize("spec_id,change,said", REFUSED)
def test_the_words_of_a_refusal(spec_id: str, change: Json, said: str) -> None:
    assert refusal(spec_id, change) == said


@pytest.mark.parametrize("spec_id,change", [
    ("Q.game_ess", {"A": [["0", "-1", "2"], ["2", "0.0", "-1"], ["-1", "2", "0"]]}), ("Q.game_ess", {"L": [["1", "0"], ["2/4", "1"]]}),
    ("Q.game_ess", {"dv": [1, "3/4"]}), ("Q.game_not_ess", {"y": ["0", 1]}), ("Q.game_potential", {"pot": ["0", "-1", "-1", 2]}),
    ("Q.game_no_potential", {"u": [["1", "-1", "-1", "2/2"], ["-1", "1", "1", "-1"]]})])
def test_every_number_is_read_as_an_exact_one(spec_id: str, change: Json) -> None:
    said = refusal(spec_id, change)
    assert said is not None and "rational" in said
