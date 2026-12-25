"""Coalition certificates (transferable-utility games, the core; lean/Custodes/Games/Core.lean, on F1).

Registered into specs.SPECS and specs.PRODUCERS by the block at the end of specs.py, so the registry keeps
one entry point. Data layout, shared by both claims:

    n       number of players, 1..8
    v       2^n exact rationals indexed by bitmask (bit i set when player i is in the coalition); the kernel
            checks v[0] = 0
    x       (Q.coop_core_member) one rational per player
    lambda  (Q.coop_core_empty) [[mask, weight], ...], masks distinct and in [1, 2^n); the kernel checks
            weight >= 0, every player covered exactly once, and the strict gap sum lam v > v[2^n - 1]

Value checks (signs, sums, the gap, v[0] = 0) are left to the kernel on purpose, so a corrupted value
reaches it and is REJECTed there. The form (the length of v, a mask out of range or repeated) is tested twice: by
the decoder, which can name the entry, and by the kernel (`worthsOK`, `weightsOK` of Games/CoreData.lean), which
decides. Without the kernel's test there is no game to state the claim about.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction as F
from typing import TypedDict

from . import coop
from .schema import SchemaError, dec_q, dec_vec, enc_q, is_list
from .specs import LP, Data, Produced, Spec, TypedSpec, as_written, lq, lvec

CO = "Custodes.Games."
MAX_PLAYERS = coop.MAX_PLAYERS


def int_in(v: object, what: str, lo: int, hi: int) -> int:
    """A JSON integer (not a bool, not a string) with lo <= v < hi."""
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v < hi:
        raise SchemaError(f"{what} must be an integer in [{lo}, {hi}), got {v!r}")
    return v


def _coop_core(data: Data) -> tuple[int, list[F]]:
    n = int_in(data.get("n"), "n", 1, MAX_PLAYERS + 1)
    raw = data.get("v")
    if not is_list(raw) or len(raw) != 1 << n:
        raise SchemaError(f"v must list 2^n = {1 << n} values, one per coalition bitmask")
    return n, dec_vec(raw, dec_q, 1 << n)


def decode_lambda(v: object, n: int) -> list[tuple[int, F]]:
    if not is_list(v) or not v:
        raise SchemaError("lambda must be a nonempty list of [mask, weight] pairs")
    out: list[tuple[int, F]] = []
    seen: set[int] = set()
    for k, p in enumerate(v):
        if not is_list(p) or len(p) != 2:
            raise SchemaError(f"lambda[{k}] must be a [mask, weight] pair")
        m = int_in(p[0], f"lambda[{k}] mask", 1, 1 << n)
        if m in seen:
            raise SchemaError(f"lambda: mask {m} appears twice")
        seen.add(m)
        out.append((m, dec_q(p[1])))
    return out


def _v_def(n: int, v: Sequence[F]) -> list[str]:
    return as_written("v", f"Finset (Fin {n}) → ℚ", "List ℚ", f"[{', '.join(lq(t) for t in v)}]",
                      CO + "worthsOK", CO + "worthsOf", str(n))


def _enc_v(n: int, v: Sequence[F]) -> Produced:
    return {"n": n, "v": [enc_q(t) for t in v]}


def _q_args(n: int, v: Sequence[F]) -> list[F]:
    if not 1 <= n <= MAX_PLAYERS or len(v) != 1 << n:
        raise SchemaError(f"need 1 <= n <= {MAX_PLAYERS} and 2^n values")
    return [F(t) for t in v]


class CoreMemberD(TypedDict):
    n: int
    v: list[F]
    x: list[F]


class QCoopCoreMember(TypedSpec[CoreMemberD]):
    """x is in the core of the TU game v: it distributes exactly v(N), and every real coalition gets at
    least its worth. One core point, not the whole core."""
    spec_id, field = "Q.coop_core_member", "Q"
    check = CO + "checkCoreMember v x"
    sound = CO + "coreMember_sound"
    statement = CO + "InCore (" + CO + "rg v) (" + LP + "rv x)"

    def decode(self, data: Data) -> CoreMemberD:
        n, v = _coop_core(data)
        return {"n": n, "v": v, "x": dec_vec(data.get("x"), dec_q, n)}

    def lean_defs(self, d: CoreMemberD) -> list[str]:
        return [*_v_def(d["n"], d["v"]), f"def x : Fin {d['n']} → ℚ := {lvec(d['x'], lq)}"]

    @staticmethod
    def produce(n: int, v: Sequence[F], x: Sequence[F] | None = None) -> Produced:
        vq = _q_args(n, v)
        try:
            pt = coop.core_point(vq, n) if x is None else list(x)
        except ValueError as e:
            raise SchemaError(str(e)) from e
        if not coop.in_core(vq, pt):
            raise SchemaError("x is not in the core")
        return {**_enc_v(n, vq), "x": [enc_q(t) for t in pt]}


class CoreEmptyD(TypedDict):
    n: int
    v: list[F]
    lam: list[tuple[int, F]]


class QCoopCoreEmpty(TypedSpec[CoreEmptyD]):
    """The core of the TU game v is empty: no real allocation is efficient and unblocked. The witness is a
    balanced family of coalitions with a strict gap (Bondareva-Shapley, the summing direction)."""
    spec_id, field = "Q.coop_core_empty", "Q"
    check = CO + "checkBalanced v lam"
    sound = CO + "coreEmpty_sound"
    statement = "∀ x : Fin {n} → ℝ, ¬ " + CO + "InCore (" + CO + "rg v) x"

    def decode(self, data: Data) -> CoreEmptyD:
        n, v = _coop_core(data)
        return {"n": n, "v": v, "lam": decode_lambda(data.get("lambda"), n)}

    def lean_defs(self, d: CoreEmptyD) -> list[str]:
        pairs = ", ".join(f"({m}, {lq(w)})" for m, w in d["lam"])
        return [*_v_def(d["n"], d["v"]),
                *as_written("lam", f"Finset (Fin {d['n']}) → ℚ", "List (ℕ × ℚ)", f"[{pairs}]",
                            CO + "weightsOK", CO + "weightsOf", str(d["n"]))]

    @staticmethod
    def produce(n: int, v: Sequence[F], lam: Sequence[tuple[int, F]] | None = None) -> Produced:
        vq = _q_args(n, v)
        try:
            w = coop.balanced_weights(vq, n) if lam is None else list(lam)
        except ValueError as e:
            raise SchemaError(str(e)) from e
        if not coop.is_balanced_gap(vq, w, n):
            raise SchemaError("lambda is not a balanced family with a strict gap")
        return {**_enc_v(n, vq), "lambda": [[m, enc_q(t)] for m, t in w]}


def register(specs: dict[str, Spec], producers: dict[str, Callable[..., Produced]]) -> None:
    for s in (QCoopCoreMember(), QCoopCoreEmpty()):
        specs[s.spec_id] = s
    producers["Q.coop_core_member"] = QCoopCoreMember.produce
    producers["Q.coop_core_empty"] = QCoopCoreEmpty.produce
