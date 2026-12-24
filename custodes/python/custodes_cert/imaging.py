"""Chains of image stages and cuts of an image into tiles (untrusted producer for the imaging certificate kinds).

A stage is what one step of an image program does to the samples: its kind, where its own error comes from, that
error e, the factor L by which it can enlarge a difference of its input, and the weights it uses, if they are listed.
With a start error d0, the final images of n stages lie at most

    U = d0 * L[0] * ... * L[n-1]  +  sum_i  e[i] * L[i+1] * ... * L[n-1]

apart (largest difference of one sample), as in lean/Custodes/Imaging/Stack.lean. The verdict against a budget t,
with M the error of a run that was really measured (lean/Custodes/Imaging/Verdict.lean):

    pass iff U < t,  fail iff t < M,  abstain otherwise

Strict inequalities only, so a budget equal to the bound or to the measured error abstains.

Nothing here is trusted: every certificate it produces is checked by the Lean kernel and re-checked by
python/check_imaging_specs.py, which shares no code with this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction as F

HALF = F(1, 2)
# where the error of a stage of each kind may come from
SOURCES = {"exact": ("proved",), "round": ("proved", "measured"), "other": ("declared", "measured")}


@dataclass(frozen=True)
class Stage:
    """One stage. No weights means that none are listed; the factor is then an assumption."""
    kind: str
    source: str
    error: F
    factor: F
    weights: tuple[F, ...] = ()


def terms(stages: Sequence[Stage]) -> list[F]:
    """What each stage adds to the bound: its own error times the factors of the later stages."""
    out: list[F] = []
    later = F(1)
    for s in reversed(stages):
        out.append(s.error * later)
        later *= s.factor
    return out[::-1]


def bound(start: F, stages: Sequence[Stage]) -> F:
    """The bound U, stage by stage."""
    d = start
    for s in stages:
        d = s.factor * d + s.error
    return d


def verdict(upper: F, measured: F, budget: F) -> str:
    if upper < budget:
        return "pass"
    return "fail" if budget < measured else "abstain"


def obstacle(stages: Sequence[Stage], measured: F, start: F, scope: str) -> str | None:
    """The reason why no certificate for these stages can be right, or None."""
    if any(s.weights and sum(map(abs, s.weights)) > s.factor for s in stages):
        return "factor_understated"
    if any(s.kind == "round" and s.source == "proved" and s.error < HALF for s in stages):
        return "rounding_error_understated"
    if scope == "all_inputs" and any(s.source == "measured" for s in stages):
        return "scope_exceeds_evidence"
    if any(s.source not in SOURCES.get(s.kind, ()) for s in stages):
        return "source_not_supported"
    if measured > bound(start, stages):
        return "measured_exceeds_bound"
    return None


def cells(size: int, tile: int) -> tuple[list[int], list[int]]:
    """Starts and ends of the cells of `tile` pixels that cut `size` pixels; the last one may be shorter."""
    starts = list(range(0, size, tile))
    return starts, [*starts[1:], size]
