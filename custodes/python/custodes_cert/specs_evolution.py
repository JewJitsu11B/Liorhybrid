"""Specs of the family F2-evo: evolutionary stability (lean/Custodes/Games/Evolution.lean) and exact potentials
(lean/Custodes/Games/Potential.lean).

This module adds its specs and producers to `specs.SPECS` and `specs.PRODUCERS` when it is imported.

    Q.game_ess           the mixture x of the symmetric game A is evolutionarily stable
    Q.game_not_ess       x is a mixture and not evolutionarily stable: the mixture y can enter
    Q.game_potential     pot is an exact potential of the game (s, u), largest at p, and p is a pure equilibrium
    Q.game_no_potential  no real function is an exact potential of (s, u): a loop of two players' changes does not close

Data (rationals are canonical strings, indices are integers; the keys are exactly those listed):

    Q.game_ess           {"A": [[q]] (n x n), "x": [q] (n), "B": [int], "L": [[q]] (m x m), "dv": [q] (m)}
                         B lists all best replies to x, strictly increasing, m of them after the first
    Q.game_not_ess       {"A", "x", "y": [q] (n)}
    Q.game_potential     {"s": [int], "u": [[q]], "pot": [q], "p": [int]}   s, u and p as in the other game kinds
    Q.game_no_potential  {"s", "u", "p", "i", "a", "j", "b"}   player i goes to a, j to b, i back, j back

The decoder refuses only a wrong form. Whether x is a mixture, B is complete, the factors fit or the loop fails to close is
the kernel's question. No certificate for `Q.game_ess` never means that x is not stable.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction as F
from typing import TypedDict

from . import evolution, games
from . import specs as _specs
from .schema import QMat, SchemaError, dec_mat, dec_q, dec_vec, is_list
from .specs import Data, G, Produced, Spec, TypedSpec, lq, lvec, mtype
# the form of a finite game and its Lean text, shared with the other game kinds
from .specs import _enc_game, _enc_vec, _game_core, _game_defs  # pyright: ignore[reportPrivateUsage]
from .specs import _llist, _nat, _prof_def, _profile  # pyright: ignore[reportPrivateUsage]

MAX_STRATEGIES = 16
REAL_X = "(fun a => (x a : ℝ))"
ESS = f"{G}IsESS (A.map (Rat.cast : ℚ → ℝ)) {REAL_X}"


def _keys(data: Data, *keys: str) -> None:
    if set(data) != set(keys):
        raise SchemaError(f"the data keys must be exactly {', '.join(keys)}")


def _vec(data: Data, key: str, n: int) -> list[F]:
    v = data[key]
    if not is_list(v) or len(v) != n:
        raise SchemaError(f"{key} must be a list of {n} entries")
    return dec_vec(v, dec_q)


def _square(data: Data, key: str, n: int) -> QMat:
    v = data[key]
    if not is_list(v) or len(v) != n or not all(is_list(r) and len(r) == n for r in v):
        raise SchemaError(f"{key} must be {n} rows of {n} entries")
    return dec_mat(v, dec_q)


def _symmetric(data: Data) -> tuple[int, QMat, list[F]]:
    """The number of strategies, the table A and the mixture x."""
    v = data["A"]
    n = len(v) if is_list(v) else 0
    if not 1 <= n <= MAX_STRATEGIES:
        raise SchemaError(f"A must have 1 to {MAX_STRATEGIES} rows")
    return n, _square(data, "A", n), _vec(data, "x", n)


def _lmat(M: QMat) -> str:
    return "Matrix.of " + lvec(M, lambda r: lvec(r, lq))


def _symmetric_defs(n: int, A: QMat, x: Sequence[F]) -> list[str]:
    return [f"def A : {mtype(n, n, 'ℚ')} := {_lmat(A)}", f"def x : Fin {n} → ℚ := {lvec(x, lq)}"]


def _enc_symmetric(A: QMat, x: Sequence[F]) -> Produced:
    return {"A": [_enc_vec(r) for r in A], "x": _enc_vec(x)}


class EssD(TypedDict):
    A: QMat
    x: list[F]
    B: list[int]
    L: QMat
    dv: list[F]


class QGameEss(TypedSpec[EssD]):
    """x is evolutionarily stable: every other real mixture earns less against x, or as much against x and less than x
    against itself."""
    spec_id, field = "Q.game_ess", "Q"
    check = G + "checkESS A x o r L dv"
    sound = G + "checkESS_sound"
    statement = ESS

    def decode(self, data: Data) -> EssD:
        _keys(data, "A", "x", "B", "L", "dv")
        n, A, x = _symmetric(data)
        raw = data["B"]
        if not is_list(raw) or not raw:
            raise SchemaError("B must be a list of at least one strategy")
        B = [_nat(v, f"B[{k}]", 0, n) for k, v in enumerate(raw)]
        if B != sorted(set(B)):
            raise SchemaError(f"B must be strictly increasing, got {B}")
        m = len(B) - 1
        return {"A": A, "x": x, "B": B, "L": _square(data, "L", m), "dv": _vec(data, "dv", m)}

    def lean_defs(self, d: EssD) -> list[str]:
        n, m = len(d["A"]), len(d["dv"])
        return [*_symmetric_defs(n, d["A"], d["x"]), f"def o : Fin {n} := {d['B'][0]}",
                f"def r : Fin {m} → Fin {n} := {lvec(d['B'][1:], str)}",
                f"def L : {mtype(m, m, 'ℚ')} := {_lmat(d['L'])}", f"def dv : Fin {m} → ℚ := {lvec(d['dv'], lq)}"]

    @staticmethod
    def produce(A: QMat, x: Sequence[F]) -> Produced:
        got = _stability(A, x)
        if isinstance(got, evolution.Refuted):
            raise SchemaError(f"not stable: the mixture {', '.join(_enc_vec(got.y))} can enter")
        if isinstance(got, evolution.Undecided):
            raise SchemaError(f"undecided: {got.why}")
        return {**_enc_symmetric(A, x), "B": got.B, "L": [_enc_vec(r) for r in got.L], "dv": _enc_vec(got.dv)}


class NotEssD(TypedDict):
    A: QMat
    x: list[F]
    y: list[F]


class QGameNotEss(TypedSpec[NotEssD]):
    """x is a mixture and not evolutionarily stable: the mixture y earns more against x, or as much against x and at least
    as much against y. x may still be an equilibrium."""
    spec_id, field = "Q.game_not_ess", "Q"
    check = G + "checkNotESS A x y"
    sound = G + "checkNotESS_sound"
    statement = f"{G}IsDist {REAL_X} ∧ ¬ {ESS}"

    def decode(self, data: Data) -> NotEssD:
        _keys(data, "A", "x", "y")
        n, A, x = _symmetric(data)
        return {"A": A, "x": x, "y": _vec(data, "y", n)}

    def lean_defs(self, d: NotEssD) -> list[str]:
        n = len(d["A"])
        return [*_symmetric_defs(n, d["A"], d["x"]), f"def y : Fin {n} → ℚ := {lvec(d['y'], lq)}"]

    @staticmethod
    def produce(A: QMat, x: Sequence[F], y: Sequence[F] | None = None) -> Produced:
        """Without y: search. With y: verify that this mixture enters."""
        if y is None:
            got = _stability(A, x)
            if isinstance(got, evolution.Stable):
                raise SchemaError("x is stable")
            if isinstance(got, evolution.Undecided):
                raise SchemaError(f"undecided: {got.why}")
            y = got.y
        else:
            _check_mixture(A, x, "x")
            _check_mixture(A, y, "y")
            if list(y) == list(x) or not evolution.refutes(A, x, y):
                raise SchemaError("y does not show that x is not stable")
        return {**_enc_symmetric(A, x), "y": _enc_vec(y)}


def _check_mixture(A: QMat, x: Sequence[F], what: str) -> None:
    n = len(A)
    if not 1 <= n <= MAX_STRATEGIES or any(len(r) != n for r in A):
        raise SchemaError(f"A must be a square table with 1 to {MAX_STRATEGIES} rows")
    if len(x) != n or not evolution.is_dist(x):
        raise SchemaError(f"{what} is not a mixture of the {n} strategies")


def _stability(A: QMat, x: Sequence[F]) -> evolution.Stable | evolution.Refuted | evolution.Undecided:
    _check_mixture(A, x, "x")
    return evolution.stability(A, x)


class PotD(TypedDict):
    s: list[int]
    u: QMat
    pot: list[F]
    p: list[int]


class QGamePotential(TypedSpec[PotD]):
    """The table pot changes by exactly what the deviating player gains, for every single change; it is largest at p, and p
    is a pure equilibrium."""
    spec_id, field = "Q.game_potential", "Q"
    check = G + "checkPotential u pot p"
    sound = G + "checkPotential_sound"
    statement = f"{G}IsExactPotential u pot ∧ (∀ q, pot q ≤ pot p) ∧ {G}IsPureNash u p"

    def decode(self, data: Data) -> PotD:
        _keys(data, "s", "u", "pot", "p")
        s, u, _, cells = _game_core(data)
        return {"s": s, "u": u, "pot": _vec(data, "pot", cells), "p": _profile(data["p"], s, "p")}

    def lean_defs(self, d: PotD) -> list[str]:
        return [*_game_defs(d["s"], d["u"]),
                f"def pot : {G}Profile {len(d['s'])} s → ℚ := {G}beliefOfList s {_llist(d['pot'])}",
                _prof_def("p", d["p"])]

    @staticmethod
    def produce(s: list[int], u: QMat, first: F = F(0)) -> Produced:
        """The potential whose value at the first profile is `first`, and its first maximizer."""
        pot = evolution.potential(s, u, first)
        if pot is None:
            raise SchemaError("the game has no exact potential")
        p = list(games.profiles(s))[pot.index(max(pot))]
        return {**_enc_game(s, u), "pot": _enc_vec(pot), "p": list(p)}


class NoPotD(TypedDict):
    s: list[int]
    u: QMat
    p: list[int]
    i: int
    a: int
    j: int
    b: int
    N: int


class QGameNoPotential(TypedSpec[NoPotD]):
    """No real function of the profile is an exact potential: with one, the gains on the loop would add up to 0."""
    spec_id, field = "Q.game_no_potential", "Q"
    check = G + "checkNoPotential u p i a j b"
    sound = G + "checkNoPotential_sound"
    statement = f"¬ ∃ P : {G}Profile {{N}} s → ℝ, {G}IsExactPotential ({G}ru u) P"

    def decode(self, data: Data) -> NoPotD:
        _keys(data, "s", "u", "p", "i", "a", "j", "b")
        s, u, n, _ = _game_core(data)
        i, j = _nat(data["i"], "i", 0, n), _nat(data["j"], "j", 0, n)
        return {"s": s, "u": u, "p": _profile(data["p"], s, "p"), "i": i,
                "a": _nat(data["a"], "a", 0, s[i]), "j": j, "b": _nat(data["b"], "b", 0, s[j]), "N": n}

    def lean_defs(self, d: NoPotD) -> list[str]:
        n = d["N"]
        return [*_game_defs(d["s"], d["u"]), _prof_def("p", d["p"]),
                f"def i : Fin {n} := {d['i']}", f"def a : Fin (s i) := ⟨{d['a']}, by decide⟩",
                f"def j : Fin {n} := {d['j']}", f"def b : Fin (s j) := ⟨{d['b']}, by decide⟩"]

    @staticmethod
    def produce(s: list[int], u: QMat) -> Produced:
        loop = evolution.bad_loop(s, u)
        if loop is None:
            raise SchemaError("every loop of two players' changes closes: the game has an exact potential")
        return {**_enc_game(s, u), "p": loop.p, "i": loop.i, "a": loop.a, "j": loop.j, "b": loop.b}


SPECS: dict[str, Spec] = {s.spec_id: s for s in (QGameEss(), QGameNotEss(), QGamePotential(), QGameNoPotential())}
PRODUCERS: dict[str, Callable[..., Produced]] = {
    "Q.game_ess": QGameEss.produce, "Q.game_not_ess": QGameNotEss.produce,
    "Q.game_potential": QGamePotential.produce, "Q.game_no_potential": QGameNoPotential.produce}

_specs.SPECS.update(SPECS)
_specs.PRODUCERS.update(PRODUCERS)
