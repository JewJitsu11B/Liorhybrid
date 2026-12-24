"""Specs of the imaging family (lean/Custodes/Imaging/Verdict.lean and Grid.lean).

Kept out of specs.py so that the shared registry changes by one appended import only; this module adds its
specs and producers to `specs.SPECS` and `specs.PRODUCERS` when it is imported (specs.py imports it last).

    Q.img_stack  a chain of n stages: the bound U on its largest sample error, a measured error M, a budget t and the
                 verdict (pass iff U < t, fail iff t < M, abstain otherwise), and the stage that adds most to U
    Q.img_grid   the cut of an image of W by H pixels into tiles that hold every pixel exactly once, and the exact
                 factors from the columns and rows of each pyramid level to those of the image

Data (all rationals are canonical strings, all sizes and positions integers):

    Q.img_stack  {"n", "d0", "kind": [word], "e_source": [word], "e": [q], "L": [q], "kernel": [[q]], "U", "M", "t",
                  "dominant", "scope": word, "verdict": word}; stage i has kind[i], e_source[i], e[i], L[i] and the
                 weights kernel[i] (an empty list: none listed)
    Q.img_grid   {"W", "H", "x0": [int], "x1": [int], "y0": [int], "y1": [int], "lw": [int], "lh": [int], "fx": [q],
                  "fy": [q]}; the columns of tile i run from x0[i] up to but not including x1[i], level k has lw[k]
                  by lh[k] pixels and the factors fx[k], fy[k]

The decoder checks the form only: keys, words, lengths, ranges, canonical and nonnegative numbers. Whether the bound,
the labels, the dominant stage, the verdict, the cells and the factors are right is the kernel's question.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction as F
from typing import TypedDict

from . import imaging
from . import specs as _specs
from .schema import SchemaError, dec_q, enc_q, is_list
from .specs import Data, Produced, Spec, TypedSpec, lq

MOD = "Custodes.Imaging."
MAX_STAGES = 64
MAX_WEIGHTS = 400           # in all stages together: so many, of any sign, the kernel decides at Lean's default limit (see _weight)
MAX_CELLS = 4096            # on each axis
MAX_LEVELS = 32
MAX_SIZE = 2 ** 53 - 1      # the largest whole number that every JSON reader keeps exactly
# JSON word -> Lean constructor
KINDS = {"exact": "exactStage", "round": "roundStage", "other": "otherStage"}
SOURCES = {"proved": "proved", "declared": "declared", "measured": "measured"}
SCOPES = {"all_inputs": "allInputs", "listed_inputs": "listedInputs"}
VERDICTS = {"pass": "pass", "fail": "fail", "abstain": "abstain"}
STACK_KEYS = ("n", "d0", "kind", "e_source", "e", "L", "kernel", "U", "M", "t", "dominant", "scope", "verdict")
GRID_KEYS = ("W", "H", "x0", "x1", "y0", "y1", "lw", "lh", "fx", "fy")


def _keys(data: Data, keys: Sequence[str]) -> None:
    if set(data) != set(keys):
        raise SchemaError(f"the data keys must be exactly {', '.join(keys)}")


def _int(v: object, what: str, lo: int, hi: int) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise SchemaError(f"{what} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


def _nonneg(v: object, what: str) -> F:
    q = dec_q(v)
    if q < 0:
        raise SchemaError(f"{what} must be nonnegative, got {enc_q(q)}")
    return q


def _word(v: object, what: str, words: dict[str, str]) -> str:
    if not isinstance(v, str) or v not in words:
        raise SchemaError(f"{what} must be one of {', '.join(words)}, got {v!r}")
    return v


def _list(v: object, what: str, lo: int, hi: int) -> list[object]:
    if not (is_list(v) and lo <= len(v) <= hi):
        raise SchemaError(f"{what} must be a list of " + (f"{lo}" if lo == hi else f"{lo} to {hi}") + " entries")
    return v


def _weight(w: F) -> str:
    """A weight with its type, whatever its sign. Lean looks for the type of a bare number in a list by itself, which took
    more than its default limit from 188 positive weights on, before the kernel was asked."""
    return f"({enc_q(w)} : ℚ)"


class StackD(TypedDict):
    d0: F
    stages: list[imaging.Stage]
    U: F
    M: F
    t: F
    dominant: int
    scope: str
    verdict: str


class QImgStack(TypedSpec[StackD]):
    """A chain of stages: U is the bound of the recorded errors and factors, each label has its reason, M is at most
    U, the dominant stage is the first largest summand of U, and the verdict follows from U, M and t."""
    spec_id, field = "Q.img_stack", "Q"
    check = MOD + "checkStack c"
    sound = MOD + "checkStack_sound"
    statement = MOD + "StackClaim c"

    def decode(self, data: Data) -> StackD:
        _keys(data, STACK_KEYS)
        n = _int(data["n"], "n", 1, MAX_STAGES)
        kind, source, e, factor, kernel = (_list(data[k], k, n, n) for k in ("kind", "e_source", "e", "L", "kernel"))
        if sum(len(w) for w in kernel if is_list(w)) > MAX_WEIGHTS:
            raise SchemaError(f"kernel holds more than {MAX_WEIGHTS} weights")
        weights = [_list(w, f"kernel[{i}]", 0, MAX_WEIGHTS) for i, w in enumerate(kernel)]
        stages = [imaging.Stage(_word(kind[i], f"kind[{i}]", KINDS), _word(source[i], f"e_source[{i}]", SOURCES),
                                _nonneg(e[i], f"e[{i}]"), _nonneg(factor[i], f"L[{i}]"),
                                tuple(dec_q(w) for w in weights[i])) for i in range(n)]
        return {"d0": _nonneg(data["d0"], "d0"), "stages": stages, "U": _nonneg(data["U"], "U"),
                "M": _nonneg(data["M"], "M"), "t": _nonneg(data["t"], "t"),
                "dominant": _int(data["dominant"], "dominant", 0, MAX_STAGES - 1),
                "scope": _word(data["scope"], "scope", SCOPES),
                "verdict": _word(data["verdict"], "verdict", VERDICTS)}

    def lean_defs(self, d: StackD) -> list[str]:
        rows = ", ".join(f"⟨.{KINDS[s.kind]}, .{SOURCES[s.source]}, {lq(s.error)}, {lq(s.factor)}, "
                         f"[{', '.join(map(_weight, s.weights))}]⟩" for s in d["stages"])
        return [f"def c : {MOD}StackCert := ⟨{lq(d['d0'])}, [{rows}], {lq(d['U'])}, {lq(d['M'])}, {lq(d['t'])}, "
                f"{d['dominant']}, .{SCOPES[d['scope']]}, .{VERDICTS[d['verdict']]}⟩"]

    @staticmethod
    def produce(stages: Sequence[imaging.Stage], measured: F, budget: F, start: F = F(0),
                scope: str = "all_inputs") -> Produced:
        why = imaging.obstacle(stages, measured, start, scope) if stages else "no stage"
        if why:
            raise SchemaError(f"no certificate for this chain: {why}")
        upper, terms = imaging.bound(start, stages), imaging.terms(stages)
        return {"n": len(stages), "d0": enc_q(start), "kind": [s.kind for s in stages],
                "e_source": [s.source for s in stages], "e": [enc_q(s.error) for s in stages],
                "L": [enc_q(s.factor) for s in stages], "kernel": [[enc_q(w) for w in s.weights] for s in stages],
                "U": enc_q(upper), "M": enc_q(measured), "t": enc_q(budget), "dominant": terms.index(max(terms)),
                "scope": scope, "verdict": imaging.verdict(upper, measured, budget)}


class GridD(TypedDict):
    W: int
    H: int
    xs: list[tuple[int, int]]
    ys: list[tuple[int, int]]
    levels: list[tuple[int, int, F, F]]


def _axis(data: Data, lo: str, hi: str) -> list[tuple[int, int]]:
    starts = _list(data[lo], lo, 1, MAX_CELLS)
    ends = _list(data[hi], hi, len(starts), len(starts))
    return [(_int(s, f"{lo}[{i}]", 0, MAX_SIZE), _int(t, f"{hi}[{i}]", 0, MAX_SIZE))
            for i, (s, t) in enumerate(zip(starts, ends))]


class QImgGrid(TypedSpec[GridD]):
    """A cut into tiles and the pyramid levels: the listed cells hold every column and every row exactly once, and each
    level factor is the size of the image over the size of the level."""
    spec_id, field = "Q.img_grid", "Q"
    check = MOD + "checkGrid c"
    sound = MOD + "checkGrid_sound"
    statement = MOD + "GridClaim c"

    def decode(self, data: Data) -> GridD:
        _keys(data, GRID_KEYS)
        lw = _list(data["lw"], "lw", 0, MAX_LEVELS)
        lh, fx, fy = (_list(data[k], k, len(lw), len(lw)) for k in ("lh", "fx", "fy"))
        return {"W": _int(data["W"], "W", 1, MAX_SIZE), "H": _int(data["H"], "H", 1, MAX_SIZE),
                "xs": _axis(data, "x0", "x1"), "ys": _axis(data, "y0", "y1"),
                "levels": [(_int(lw[k], f"lw[{k}]", 1, MAX_SIZE), _int(lh[k], f"lh[{k}]", 1, MAX_SIZE),
                            dec_q(fx[k]), dec_q(fy[k])) for k in range(len(lw))]}

    def lean_defs(self, d: GridD) -> list[str]:
        levels = ", ".join(f"⟨{w}, {h}, {lq(fx)}, {lq(fy)}⟩" for w, h, fx, fy in d["levels"])
        return [f"def c : {MOD}GridCert := ⟨{d['W']}, {d['H']}, {d['xs']}, {d['ys']}, [{levels}]⟩"]

    @staticmethod
    def produce(width: int, height: int, tile: int, levels: Sequence[tuple[int, int]] = ()) -> Produced:
        if min(width, height, tile, *(x for size in levels for x in size)) < 1:
            raise SchemaError("every size must be at least 1")
        x0, x1 = imaging.cells(width, tile)
        y0, y1 = imaging.cells(height, tile)
        return {"W": width, "H": height, "x0": x0, "x1": x1, "y0": y0, "y1": y1, "lw": [w for w, _ in levels],
                "lh": [h for _, h in levels], "fx": [enc_q(F(width, w)) for w, _ in levels],
                "fy": [enc_q(F(height, h)) for _, h in levels]}


SPECS: dict[str, Spec] = {s.spec_id: s for s in (QImgStack(), QImgGrid())}
PRODUCERS: dict[str, Callable[..., Produced]] = {"Q.img_stack": QImgStack.produce, "Q.img_grid": QImgGrid.produce}

_specs.SPECS.update(SPECS)
_specs.PRODUCERS.update(PRODUCERS)
