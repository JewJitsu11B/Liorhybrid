"""Locality from self-chosen flair, and partial identification of the locality effect when most
locality labels are missing.

Setting (within one side s, at the population level, all quantities are shares of side-s posts):
  q_L, q_D   shares of posts whose flair says local / distant (assumed truthful),
  u          share with unknown locality (no flair, or a non-locational flair),
  t_L, t_D   outcome prevalence (e.g. T4) among flaired-local / flaired-distant posts,
  p_U        outcome prevalence among unknown-locality posts (estimable: their text is coded).
Unknown posts are truly local with share lam in [lam_lo, lam_hi] of u, and y is the outcome mass
among the unknown posts that are truly local. Then
  theta_L = (q_L t_L + y) / (q_L + lam u),
  theta_D = (q_D t_D + p_U u - y) / (q_D + (1 - lam) u),
with y in [max(0, lam u - (1 - p_U) u), min(lam u, p_U u)].
The target is Delta = theta_D - theta_L (distance effect on the outcome).

For fixed lam, Delta is strictly decreasing in y (theta_L increases, theta_D decreases), so its
extremes over y are at the two endpoints. The bounds over lam are found on a grid of lam plus the
grid endpoints; Delta is continuous in lam, so a fine grid converges to the exact bound (grid
error is checked against a much finer grid in check_locality).

Ladder of assumptions (Manski), weakest first:
  1. worst case: lam in [0, 1], y anywhere feasible;
  2. bounded lam: lam in [r - delta, r + delta], r the local share among flaired posts;
  3. no reversal: among the unflaired, the locality gradient has the flaired gradient's sign and
     is no larger (contains both "no gradient among the unflaired" and the MAR value);
  4. MAR: flairing independent of the outcome given side, giving the point estimate t_D - t_L.
Each rung is an explicit assumption; the report shows how much of a result each one buys.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

# Coarse categories. Raw flair strings stay in the untracked scrape; only categories are analysed.
LOCAL_ISR = re.compile(r"\bisraeli?\b|:il:|ישראל|[\u0590-\u05FF]{3,}|sabra|tel aviv|jerusalem|haifa", re.I)
LOCAL_PAL = re.compile(r"\bpalestinian\b|\bgaza(n)?\b|west bank|ramallah|فلسطين|غزة", re.I)
REGIONAL = re.compile(r"\b(jordan|lebanon|lebanese|egypt|egyptian|syria|syrian|iraq|iraqi|saudi|arabia|algeria|"
                      r"morocco|tunisia|kuwait|qatar|uae|emirati|yemen|libya|iran|iranian|turkey|turkish)\b|"
                      r"[\U0001F1E9][\U0001F1FF]", re.I)
DISTANT = re.compile(r"diaspora|\b(usa|us|american|america|canada|canadian|uk|british|england|europe|european|"
                     r"german|germany|france|french|dutch|netherlands|czechia|australia|australian|ireland|irish|"
                     r"sweden|swedish|norway|spain|italy|poland|brazil|argentina|mexico|india|indian)\b", re.I)


def flair_category(flair: str | None) -> str:
    """local_isr | local_pal | regional | distant | ambiguous | nonlocational | none.

    Order matters. 'diaspora' plus 'Israeli' is distant (a diaspora Israeli lives abroad). A flair
    that names both a local and a distant place without 'diaspora' is ambiguous, not guessed.
    """
    if flair is None or not flair.strip():
        return "none"
    f = flair.strip()
    if re.search(r"diaspora", f, re.I):
        return "distant"
    li, lp, rg, ds = bool(LOCAL_ISR.search(f)), bool(LOCAL_PAL.search(f)), bool(REGIONAL.search(f)), bool(DISTANT.search(f))
    hits = [k for k, v in (("local_isr", li), ("local_pal", lp), ("regional", rg), ("distant", ds)) if v]
    if not hits:
        return "nonlocational"
    if len(hits) > 1:
        return "ambiguous"
    return hits[0]


@dataclass(frozen=True)
class Inputs:
    q_L: float
    q_D: float
    u: float
    t_L: float
    t_D: float
    p_U: float


def delta_at(inp: Inputs, lam: float, y: float) -> float:
    th_L = (inp.q_L * inp.t_L + y) / (inp.q_L + lam * inp.u)
    th_D = (inp.q_D * inp.t_D + inp.p_U * inp.u - y) / (inp.q_D + (1.0 - lam) * inp.u)
    return th_D - th_L


def y_range(inp: Inputs, lam: float) -> tuple[float, float]:
    lo = max(0.0, lam * inp.u - (1.0 - inp.p_U) * inp.u)
    hi = min(lam * inp.u, inp.p_U * inp.u)
    return lo, hi


def _extreme(f: "Callable[[float], float]", lo: float, hi: float, grid: int, sign: float, levels: int = 4) -> float:
    """sign * max over [lo, hi] of sign * f, by a grid followed by nested local refinement around
    the best few grid cells (each level zooms into the two neighbouring cells). Converges to the
    exact extreme for piecewise-smooth f; check_locality compares against a much finer grid."""
    best: list[tuple[float, float]] = []
    a_, b_ = lo, hi
    for _ in range(levels + 1):
        n = grid
        pts = [a_ + (b_ - a_) * i / (n - 1) for i in range(n)] if b_ > a_ else [a_]
        vals = sorted(((sign * f(x), x) for x in pts), reverse=True)
        best.append(vals[0])
        h = (b_ - a_) / (n - 1) if n > 1 and b_ > a_ else 0.0
        x0 = vals[0][1]
        a_, b_ = max(lo, x0 - h), min(hi, x0 + h)
        if h == 0.0:
            break
    return sign * max(v for v, _ in best)


def bounds(inp: Inputs, lam_lo: float = 0.0, lam_hi: float = 1.0, grid: int = 2001) -> tuple[float, float]:
    """Sharp bounds on Delta for lam in [lam_lo, lam_hi]: exact in y (Delta decreases in y, so the
    extremes over y are the endpoints), refined grid search in lam."""
    if not (inp.q_L > 0 and inp.q_D > 0):
        raise ValueError("need flaired posts in both locality groups")
    lam_lo, lam_hi = max(0.0, lam_lo), min(1.0, lam_hi)
    hi = _extreme(lambda lam: delta_at(inp, lam, y_range(inp, lam)[0]), lam_lo, lam_hi, grid, 1.0)
    lo = _extreme(lambda lam: delta_at(inp, lam, y_range(inp, lam)[1]), lam_lo, lam_hi, grid, -1.0)
    return lo, hi


def bounds_no_reversal(inp: Inputs, lam_lo: float, lam_hi: float, grid: int = 2001, agrid: int = 401) -> tuple[float, float]:
    """Bounds on Delta under 'no reversal': among unknown-locality posts the locality gradient
    g_U = b - a (distant rate b minus local rate a) has the same sign as the flaired gradient
    g = t_D - t_L and is no larger in magnitude, i.e. g_U in [0, g] (or [g, 0] if g < 0), with
    lam * a + (1 - lam) * b = p_U and a, b in [0, 1]. Contains g_U = 0 (no gradient among the
    unflaired) and g_U = g (the flaired gradient carries over), so it nests the MAR value
    whenever MAR is consistent with the data."""
    g = inp.t_D - inp.t_L
    glo, ghi = (0.0, g) if g >= 0 else (g, 0.0)
    lam_lo, lam_hi = max(0.0, lam_lo), min(1.0, lam_hi)
    lo, hi = float("inf"), float("-inf")
    for i in range(grid):
        lam = lam_lo + (lam_hi - lam_lo) * i / (grid - 1)
        for j in range(agrid):
            gu = glo + (ghi - glo) * j / (agrid - 1)
            a_ = inp.p_U - (1.0 - lam) * gu      # from lam a + (1-lam)(a + gu) = p_U
            b_ = a_ + gu
            if not (0.0 <= a_ <= 1.0 and 0.0 <= b_ <= 1.0):
                continue
            d = delta_at(inp, lam, lam * inp.u * a_)
            lo, hi = min(lo, d), max(hi, d)
    return lo, hi


def mar_point(inp: Inputs) -> float:
    """Point estimate under missing-at-random locality: flaired contrast."""
    return inp.t_D - inp.t_L


def ladder(inp: Inputs, deltas: tuple[float, ...] = (0.05, 0.1, 0.2)) -> dict[str, tuple[float, float]]:
    r = inp.q_L / (inp.q_L + inp.q_D)
    out = {"worst_case": bounds(inp)}
    for d in deltas:
        out[f"lam_within_{d}_of_flaired_share"] = bounds(inp, r - d, r + d)
        out[f"lam_within_{d}_and_no_reversal"] = bounds_no_reversal(inp, r - d, r + d)
    out["no_reversal_lam_free"] = bounds_no_reversal(inp, 0.0, 1.0)
    m = mar_point(inp)
    out["MAR"] = (m, m)
    return out
