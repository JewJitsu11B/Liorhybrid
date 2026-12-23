"""The error bound of a chain of image stages composed before the factor is taken, and four rules for its design.

With a start error d0 and own errors e[i], the final samples of n stages lie at most

    d0 * K[0]  +  sum_i  e[i] * K[i+1]

apart (largest difference of one sample), where K[i] is a factor of everything from stage i on, taken together. This is
the theorem `composed_bound` of lean/Custodes/Imaging/Compose.lean; the product of the single factors is one allowed K,
and the worst one. Linear stages in a row are one linear stage, so its factor is the largest absolute row sum of the
composed map. Two things forbid that: a clamp between the stages, and a border that is not the stated one. So

    a run is a maximal row of `stencil` stages along one axis, with one border rule and no clamp between them;
    the factor is composed inside a run and multiplied across runs.

What a plan does not state about these is read as the worse case. No word about a clamp counts as a clamp. Without a border
rule or without the row length nothing is composed, and the factor of a stencil is the sum of its absolute weights, which
holds for every border and length. The other words have a default: the axis is x, and a stage neither rounds nor encodes.

The row length `width` counts the samples along axis x. It is not the length along y, and `blocks` make rows shorter. The
factor is then the largest over all lengths that remain possible: with a repeated border a short row can have a larger
factor than a long one. Stages of kind `other` are taken as written: their factor is the stated one, and they keep the row
length. Where one changes it, `width` stays unstated.

Exact fractions only. The kernel does not check these numbers: a composed bound is a value beside a certificate, and
`check_composed` computes it anew.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from math import lcm

HALF = F(1, 2)
Exact = F | int
KINDS = ("stencil", "blocks", "table", "other")
BORDERS = ("ring", "edge", None)
ENCODINGS = ("none", "lossless", "lossy")
E_SOURCES = ("proved", "declared", "measured", None)
LEVEL_SOURCES = ("base", "previous_level", None)


class Refused(ValueError):
    """A chain or a value that is refused, with its reason as one word."""

    def __init__(self, reason: str, text: str) -> None:
        super().__init__(f"{reason}: {text}")
        self.reason = reason


def _is(v: object, *types: type) -> bool:
    return isinstance(v, types) and not isinstance(v, bool)


def _flag(name: str, v: object) -> None:
    if not isinstance(v, bool):
        raise TypeError(f"{name}: {v!r} is not True or False")


def _exact(name: str, *values: object) -> None:
    for v in values:
        if not _is(v, int, F):
            raise TypeError(f"{name}: {v!r} is not an exact fraction")


def _word(name: str, value: object, words: tuple[object, ...]) -> None:
    if value not in words:
        raise ValueError(f"{name}: {value!r} is not one of {words}")


@dataclass(frozen=True)
class Stage:
    """One stage. `None` means that the plan does not state it.

    `stencil`: sample p is the sum of kernel[j] times sample p + j - len(kernel) // 2, along `axis`, plus any offset;
    `border` says what stands outside the row: `ring` the other end, `edge` the last sample repeated. `blocks`: means over
    blocks of samples. `table`: a lookup table, straight lines between its entries. `clamp`: the samples are cut to a range
    after the ideal stage. `rounded` and `encode` belong to the actual stage, so they enter through its own error `e`.
    """
    name: str
    kind: str
    kernel: tuple[Exact, ...] | None = None
    border: str | None = None
    axis: str = "x"
    table: tuple[Exact, ...] | None = None
    factor: Exact | None = None
    clamp: bool | None = None
    rounded: bool = False
    encode: str = "none"
    e: Exact | None = None
    e_source: str | None = None

    def __post_init__(self) -> None:
        _word("kind", self.kind, KINDS)
        _word("border", self.border, BORDERS)
        _word("axis", self.axis, ("x", "y"))
        _word("encode", self.encode, ENCODINGS)
        _word("e_source", self.e_source, E_SOURCES)
        _flag("rounded", self.rounded)
        if self.clamp is not None:
            _flag("clamp", self.clamp)
        for word, weights in (("stencil", self.kernel), ("table", self.table)):
            if (self.kind == word) != bool(weights):
                raise ValueError(f"{self.name}: a stage of kind {word}, and no other, has the numbers of a {word}")
            _exact(self.name, *(weights or ()))
        for number in (self.factor, self.e):
            if number is not None:
                _exact(self.name, number)
                if number < 0:
                    raise ValueError(f"{self.name}: a factor or an error below 0")


@dataclass(frozen=True)
class Chain:
    """Stages in their order, the error `d0` before the first, the row length, where a pyramid level is taken from, and the
    bound that the plan states for the whole chain."""
    d0: Exact
    stages: tuple[Stage, ...]
    width: int | None = None
    level_source: str | None = None
    bound: Exact | None = None

    def __post_init__(self) -> None:
        _exact("d0", self.d0)
        _word("level_source", self.level_source, LEVEL_SOURCES)
        if self.bound is not None:
            _exact("bound", self.bound)
        if self.d0 < 0:
            raise ValueError("d0: an error below 0")
        if self.width is not None and (not _is(self.width, int) or self.width < 1):
            raise ValueError("width: the number of samples in a row, at least 1")


@dataclass(frozen=True)
class Violation:
    """A broken rule: its number, the reason as one word, the index of the stage (None: the whole chain), and a sentence."""
    rule: int
    reason: str
    stage: int | None
    text: str


# ------------------------------------------------------------------------------------------- factors

@lru_cache(maxsize=4096)
def _row_sum(kernels: tuple[tuple[Exact, ...], ...], border: str, n: int) -> F:
    """The largest absolute row sum of the composed map of these stencils, first to last, on `n` samples."""
    scale = 1
    whole: list[list[int]] = []
    for weights in kernels:                                 # whole numbers over one denominator
        d = lcm(*(F(w).denominator for w in weights))
        scale *= d
        whole.append([int(w * d) for w in weights])
    best = 0
    for p in range(n):
        row = {p: 1}                                        # which samples the output sample p reads, from the last stage back
        for k in reversed(whole):
            before: dict[int, int] = {}
            for q, a in row.items():
                for j, w in enumerate(k):
                    s = q + j - len(k) // 2
                    s = s % n if border == "ring" else min(max(s, 0), n - 1)
                    before[s] = before.get(s, 0) + a * w
            row = before
        best = max(best, sum(map(abs, row.values())))
    return F(best, scale)


def _run_factor(chain: Chain, first: int, last: int) -> F:
    """The factor of the stencils first .. last of one run."""
    s = chain.stages[first]
    kernels = tuple(tuple(x.kernel or ()) for x in chain.stages[first:last + 1])
    if s.border is None or chain.width is None:             # a run of one stage, see _runs
        return sum((abs(F(w)) for w in kernels[0]), F(0))
    longest = 4 * sum(len(k) // 2 for k in kernels) + 3     # from here on (in fact from 2R + 1 on) the factor stays the same
    shorter = any(x.kind == "blocks" for x in chain.stages[:first])
    if s.axis == "x" and not shorter:
        return _row_sum(kernels, s.border, min(chain.width, longest))
    top = min(chain.width, longest) if s.axis == "x" else longest
    return max(_row_sum(kernels, s.border, n) for n in range(1, min(top, longest // 2) + 1))


def _runs(chain: Chain, start: int) -> Iterator[tuple[int, int]]:
    """First and last stage of each run from stage `start` on; a stage that is no stencil stands alone."""
    stages, i = chain.stages, start
    while i < len(stages):
        j = i
        while (j + 1 < len(stages) and stages[j].kind == stages[j + 1].kind == "stencil" and stages[j].clamp is False
               and stages[j].border == stages[j + 1].border is not None and stages[j].axis == stages[j + 1].axis
               and chain.width is not None):
            j += 1
        yield i, j
        i = j + 1


def _factor(chain: Chain, first: int, last: int) -> F:
    s = chain.stages[first]
    if s.kind == "stencil":
        return _run_factor(chain, first, last)
    if s.kind == "blocks":
        return F(1)
    if s.kind == "table":
        t = s.table or ()
        return max((abs(F(b) - a) for a, b in zip(t, t[1:])), default=F(0))
    if s.factor is None:
        raise Refused("factor_missing", f"stage {first} ({s.name}) states no factor")
    return F(s.factor)


def _later(chain: Chain, start: int) -> F:
    """K[start]: the factor of the stages from `start` on, taken together."""
    k = F(1)
    for first, last in _runs(chain, start):
        k *= _factor(chain, first, last)
    return k


def composed_bound(chain: Chain) -> F:
    """d0 * K[0] + sum of e[i] * K[i+1]. Refused if an own error or the factor of an `other` stage is not stated."""
    total = F(chain.d0) * _later(chain, 0)
    for i, s in enumerate(chain.stages):
        if s.e is None:
            raise Refused("own_error_missing", f"stage {i} ({s.name}) states no own error")
        total += s.e * _later(chain, i + 1)
    return total


def check_composed(chain: Chain, value: Exact) -> None:
    """Refuses `value` unless it is exactly the composed bound of the chain."""
    true = composed_bound(chain)
    if not _is(value, int, F) or value != true:
        raise Refused("composed_bound_mismatch", f"stated {value}, computed {true}")


# ------------------------------------------------------------------------------------------- the four rules

def _needs_bound(chain: Chain) -> list[tuple[int, str, str]]:
    """The rules that ask for a stated bound: number, reason and why."""
    rounded = sum(s.rounded for s in chain.stages)
    lossy = sum(s.encode == "lossy" for s in chain.stages)
    out: list[tuple[int, str, str]] = []
    if chain.level_source == "previous_level":              # its repeated rounding is what this rule is about
        out.append((2, "chained_level_without_bound", "the level is made from the previous one: take it from level 0"))
    elif rounded > 1:
        out.append((1, "rounded_more_than_once", f"{rounded} stages round: compose exactly and round once"))
    if lossy > 1:
        out.append((3, "second_lossy_encode", f"{lossy} stages encode with loss: encode with loss once"))
    return out


def _stage_violations(chain: Chain) -> Iterator[Violation]:
    for i, s in enumerate(chain.stages):
        at = f"stage {i} ({s.name})"
        if s.e is None and (s.encode == "lossy" or chain.bound is not None):
            yield Violation(3 if s.encode == "lossy" else 1, "own_error_missing", i, f"{at} states no own error e")
        if s.rounded and s.e is not None and s.e < HALF and s.e_source != "measured":
            yield Violation(1, "rounding_error_understated", i, f"{at} rounds: its own error is at least 1/2 unless it was measured, stated {s.e}")
        if s.factor is None:
            yield Violation(4, "factor_missing", i, f"{at} states no factor")
        elif s.factor < (true := _factor(chain, i, i)):
            yield Violation(4, "factor_understated", i, f"{at} states the factor {s.factor}, computed {true}")


def violations(chain: Chain) -> list[Violation]:
    """Every rule that the plan breaks; an empty list if it breaks none.

    1 compose exactly and round once, 2 take each pyramid level from level 0, 3 at most one lossy encode, 4 state every
    factor. Rules 1 to 3 may be left if the plan states a `bound` for the whole chain, at least the composed one."""
    asked = _needs_bound(chain)
    if chain.bound is None:
        out = [Violation(rule, reason, None, f"{why}, or state a bound") for rule, reason, why in asked]
    else:
        out = list[Violation]()
        try:
            true = composed_bound(chain)
        except Refused:                                     # what is missing is named with its stage below
            pass
        else:
            if chain.bound < true:
                out.append(Violation(asked[0][0] if asked else 1, "bound_understated", None,
                                     f"stated {chain.bound}, needed {true}"))
    return out + list(_stage_violations(chain))
