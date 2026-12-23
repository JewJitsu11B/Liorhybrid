"""Independent checks for quant/posterior.py and for the committed results in quant/results/.

The script reads committed aggregates only: the sufficient statistics of the coded sample
(gold_cells.json: per sampling cell N, n, counts of theme configurations and of stances; and
gold_cells_recoded.json, the same with second-round codes for the posts coded twice), the results,
the frame summary, the attrition log, the agreement files and the coverage study. No post text is
needed or read.

Fractions      prior and posterior identities of the Dirichlet model; the Beta-binomial law by rising
               factorials (a derivation that shares nothing with the module's); closed-form means;
               design-weighted estimates; Fisher's exact test; Bonferroni levels; the true shares of
               the coverage study's synthetic populations.
SymPy          the pmf ratio and starting value the module uses follow from the Beta-binomial pmf.
python-flint   Arb ball arithmetic: certified enclosures of every posterior probability the paper
               compares with a threshold (both priors, the one-code changes, both coding rounds), of
               one large cell's pmf, and of the bounds for the process reading of the headline contrast.
Z3             the integer threshold behind P(share_a > share_b) is right for every pair of frame sizes.
Hypothesis     vectorised JS equals the scalar one; the projection bounds contain D at every sampled
               point of the box; Fisher's test against brute-force enumeration.
beartype, jaxtyping   runtime types and array shapes of the public functions.
Recomputation  the committed results are reproduced from the committed sufficient statistics, and a
               short rerun of the coverage study agrees with the committed one within sampling error.
Cross-checks   frame sizes, attrition counts, agreement files and the two sets of cells agree with
               each other wherever they overlap.

Prints PASS/FAIL counts.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "quant"))

import flint
import numpy as np
import sympy as sp
import z3
from beartype import beartype
from beartype.roar import BeartypeException
from hypothesis import given, settings
from hypothesis import strategies as st
from jaxtyping import Float, jaxtyped

import coverage_posterior as cp
import divergence as dv
import posterior as po

PASS = 0
FAIL = 0


def check(name: str, ok: bool) -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL", name)


def read(name: str) -> Any:
    return json.loads((HERE / "quant/results" / name).read_text())


CELLS = po.load_cells(str(HERE / "quant/results/gold_cells.json"))
CELLS2 = po.load_cells(str(HERE / "quant/results/gold_cells_recoded.json"))
RES: dict[str, Any] = read("posterior.json")
RES2: dict[str, Any] = read("posterior_recoded.json")
ATTR: dict[str, dict[str, int]] = read("attrition.json")
FRM: dict[str, Any] = read("frames.json")
AGR: dict[str, Any] = read("intercoder_agreement.json")
AGR2: dict[str, Any] = read("intercoder_agreement_round2.json")
STAB: dict[str, Any] = read("recode_stability.json")
COV: dict[str, Any] = read("coverage_posterior.json")
FRAMES = {"P1|scrape": ["P1__tg_qudsnen"], "P2|media": ["P2__tg_iltv_en", "P2__tg_jpost_en"],
          "P2|open:gramgrin": ["P2__hf_gramgrin_telegram"], "P2|scrape": ["P2__reddit_israel_comments"],
          "P3|open:wdj1995": ["P3__hf_wdj1995_western"], "P3|scrape": ["P3__reddit_palestine_comments"]}
K, THEMES = po.K, po.THEMES
HALF = Fraction(1, 2)

# ---------- sufficient statistics are consistent with the frames ----------
check("results cover the same strata as the cells", sorted(RES["strata"]) == sorted(CELLS))
for s, cs in CELLS.items():
    check(f"{s}: frame size equals posts kept by the inclusion rules",
          sum(c.N for c in cs) == sum(ATTR[f]["kept"] for f in FRAMES[s]))
    check(f"{s}: cells are (ordinary, flagged) or a subset", [c.rare for c in cs] == sorted({c.rare for c in cs}))
    for c in cs:
        check(f"{s}/{c.rare}: counts add up", sum(c.conf) == c.n == sum(c.stance) and 0 < c.n <= c.N)
    check(f"{s}: frame summary agrees with the cells and with the attrition log",
          FRM[s]["posts"] == sum(c.N for c in cs) == sum(FRM[s]["frames"].values()) == sum(FRM[s]["script"].values())
          and all(FRM[s]["frames"][f.split("__", 1)[1]] == ATTR[f]["kept"] for f in FRAMES[s])
          and FRM[s]["posts_with_date"] <= FRM[s]["posts"] and FRM[s]["first_day"] <= FRM[s]["last_day"])
check("frame summary and attrition log cover exactly the strata and frames used",
      sorted(FRM) == sorted(CELLS) and sorted(ATTR) == sorted(f for fs in FRAMES.values() for f in fs))
for f, a_ in ATTR.items():
    check(f"{f}: posts kept = raw posts minus those removed by each inclusion rule",
          a_["kept"] == a_["raw"] - sum(a_[f"IC{i}"] for i in range(1, 6)))

# ---------- agreement files and the second coding round ----------
n_all = sum(c.n for cs in CELLS.values() for c in cs)
check("agreement file covers every coded post", AGR["n"] == n_all and not AGR["missing"])
check("design-weighted agreement is reported per stratum on that stratum's coded posts",
      AGR["design_weighted"]["all strata"]["n"] == n_all
      and all(AGR["design_weighted"][s]["n"] == sum(c.n for c in cs) for s, cs in CELLS.items()))
check("round 2 coded the new stratum's posts and the posts coded twice",
      AGR2["n"] == sum(c.n for c in CELLS["P2|media"]) + STAB["n"] and STAB["n"] == sum(STAB["by_stratum"].values()))
for s in CELLS:
    moved: dict[str, int] = STAB["changes_by_stratum"].get(s, {})
    check(f"{s}: second-round cells keep the sampling design",
          [(c.rare, c.N, c.n) for c in CELLS2[s]] == [(c.rare, c.N, c.n) for c in CELLS[s]])
    ok = True
    for i, t in enumerate(THEMES):
        net = moved.get(f"{t}: 0 to 1", 0) - moved.get(f"{t}: 1 to 0", 0)
        ok = ok and sum(c.positives()[i] for c in CELLS2[s]) - sum(c.positives()[i] for c in CELLS[s]) == net
    for j, name in enumerate(po.STANCES):
        net = (sum(v for k, v in moved.items() if k.startswith("stance: ") and k.endswith(f" to {name}"))
               - sum(v for k, v in moved.items() if k.startswith(f"stance: {name} to ")))
        ok = ok and sum(c.stance[j] for c in CELLS2[s]) - sum(c.stance[j] for c in CELLS[s]) == net
    check(f"{s}: second-round cells differ from the first by exactly the recorded code changes", ok)
for t in THEMES:
    up = sum(m.get(f"{t}: 0 to 1", 0) for m in STAB["changes_by_stratum"].values())
    down = sum(m.get(f"{t}: 1 to 0", 0) for m in STAB["changes_by_stratum"].values())
    check(f"{t}: changes per stratum add up to the totals of the stability file",
          (up, down) == (STAB[t]["changed_0_to_1"], STAB[t]["changed_1_to_0"])
          and STAB[t]["second_round_positive"] - STAB[t]["first_round_positive"] == up - down)

# ---------- Fractions: the prior on configurations has the stated marginals ----------
for mass, c in ((Fraction(1), HALF), (Fraction(2), Fraction(1))):
    ok = all(sum(mass / po.NCONF for j in range(po.NCONF) if (j >> i) & 1) == c
             and sum(mass / po.NCONF for j in range(po.NCONF) if not (j >> i) & 1) == c for i in range(K))
    check(f"prior mass {mass}: every theme's marginal is Beta({c}, {c})", ok)
for s, cs in CELLS.items():
    for c in cs:
        x = c.positives()
        ok = all(sum(Fraction(c.conf[j]) + Fraction(1, po.NCONF) for j in range(po.NCONF) if (j >> i) & 1) == x[i] + HALF
                 and sum(Fraction(c.conf[j]) + Fraction(1, po.NCONF) for j in range(po.NCONF) if not (j >> i) & 1)
                 == c.n - x[i] + HALF for i in range(K))
        check(f"{s}/{c.rare}: posterior marginal is Beta(x + 1/2, n - x + 1/2) for every theme", ok)


# ---------- Fractions: Beta-binomial law by rising factorials, against the module ----------
def rising(x: Fraction, k: int) -> Fraction:
    out = Fraction(1)
    for i in range(k):
        out *= x + i
    return out


def bb_exact(n: int, a: Fraction, b: Fraction) -> list[Fraction]:
    den = rising(a + b, n)
    return [math.comb(n, j) * rising(a, j) * rising(b, n - j) / den for j in range(n + 1)]


worst = 0.0
for n, a2, b2 in itertools.product((0, 1, 7, 30, 60), (1, 2, 3, 9, 61), (1, 2, 5, 61)):
    a, b = Fraction(a2, 2), Fraction(b2, 2)
    ex = bb_exact(n, a, b)
    check(f"exact Beta-binomial({n},{a},{b}) sums to 1", sum(ex) == 1)
    check(f"exact Beta-binomial({n},{a},{b}) mean is n a / (a + b)", sum(j * v for j, v in enumerate(ex)) == n * a / (a + b))
    got = po.betabinom_pmf(n, float(a), float(b))
    worst = max(worst, max(abs(float(e) - g) for e, g in zip(ex, got, strict=True)))
check("module pmf equals the exact pmf to 1e-12 on the grid", worst < 1e-12)

# ---------- SymPy: the recurrence and starting value the module uses ----------
n_, j_, a_, b_ = sp.symbols("n j a b", positive=True)


def pmf_sym(jj: Any) -> Any:
    return (sp.binomial(n_, jj) * sp.gamma(jj + a_) * sp.gamma(n_ - jj + b_) / sp.gamma(n_ + a_ + b_)
            * sp.gamma(a_ + b_) / (sp.gamma(a_) * sp.gamma(b_)))


ratio = sp.gammasimp((pmf_sym(j_ + 1) / pmf_sym(j_)).rewrite(sp.gamma))
check("pmf(j+1)/pmf(j) = (n-j)(a+j)/((j+1)(b+n-j-1))",
      sp.simplify(ratio - (n_ - j_) * (a_ + j_) / ((j_ + 1) * (b_ + n_ - j_ - 1))) == 0)
check("pmf(0) = Gamma(n+b) Gamma(a+b) / (Gamma(n+a+b) Gamma(b))",
      sp.simplify(sp.gammasimp(pmf_sym(0).rewrite(sp.gamma))
                  - sp.gamma(n_ + b_) * sp.gamma(a_ + b_) / (sp.gamma(n_ + a_ + b_) * sp.gamma(b_))) == 0)

# ---------- closed-form means and design-weighted estimates, against the pmf and the results ----------
for s, cs in CELLS.items():
    big = sum(c.N for c in cs)
    for i, t in enumerate(THEMES):
        xs = [c.positives()[i] for c in cs]
        em = sum((Fraction(x) + Fraction(c.N - c.n) * (x + HALF) / (c.n + 1) for c, x in zip(cs, xs, strict=True)),
                 Fraction(0)) / big
        pmf = po.count_pmf(cs, xs)
        r = RES["strata"][s]["prevalence"][t]
        check(f"{s} {t}: pmf has support 0..N and sums to 1", len(pmf) == big + 1 and abs(float(pmf.sum()) - 1) < 1e-10)
        check(f"{s} {t}: pmf mean equals the closed form", abs(float(np.dot(pmf, np.arange(big + 1))) / big - float(em)) < 1e-10)
        check(f"{s} {t}: reported mean", r["mean"] == round(float(em), 5))
        hte = sum((Fraction(c.N * x, c.n) for c, x in zip(cs, xs, strict=True)), Fraction(0)) / big
        check(f"{s} {t}: reported design-weighted estimate", r["design_weighted"] == round(float(hte), 5))
        check(f"{s} {t}: coded positives", r["coded_positives"] == sum(xs))
        # interval definition: mass at least the level, and no shorter equal-tailed choice
        cdf = np.cumsum(pmf)
        for key, level in (("ci95_counts", 0.95), ("box_counts", 1 - 0.05 / (2 * K))):
            lo, hi = r[key]
            held = float(cdf[hi] - (cdf[lo - 1] if lo > 0 else 0.0))
            tail = (1 - level) / 2
            check(f"{s} {t} {key}: posterior mass at least the level", held >= level - 1e-12)
            check(f"{s} {t} {key}: lower limit is the first count with cdf >= tail, or 0 when no positive was coded",
                  (sum(xs) == 0 and lo == 0) or bool(cdf[lo] >= tail and (lo == 0 or cdf[lo - 1] < tail)))
            check(f"{s} {t} {key}: upper limit is the first count with cdf >= 1 - tail",
                  bool(cdf[hi] >= 1 - tail - 1e-15 and (hi == 0 or cdf[hi - 1] < 1 - tail)))


# ---------- Arb: certified enclosures ----------
flint.ctx.prec = 256
ARB = flint.arb


def arb_bb(n: int, a: Fraction, b: Fraction) -> list[Any]:
    """Beta-binomial pmf in ball arithmetic: pmf(0) = (b)_n / (a+b)_n, then the ratio recurrence."""
    av, bv = ARB(a.numerator) / a.denominator, ARB(b.numerator) / b.denominator
    w = ARB(1)
    for i in range(n):
        w = w * (bv + i) / (av + bv + i)
    out = [w]
    for j in range(n):
        w = w * (n - j) * (av + j) / ((j + 1) * (bv + n - j - 1))
        out.append(w)
    return out


def arb_count_pmf(cs: list[po.Cell], coded: list[int], c: Fraction) -> list[Any]:
    total = flint.arb_poly([ARB(1)])
    for cell, x in zip(cs, coded, strict=True):
        part = [ARB(0)] * x + arb_bb(cell.N - cell.n, x + c, cell.n - x + c) + [ARB(0)] * (cell.n - x)
        total = total * flint.arb_poly(part)
    big = sum(cell.N for cell in cs)
    return [total[k] for k in range(big + 1)]


def arb_prob_greater(pa: list[Any], pb: list[Any]) -> Any:
    na, nb = len(pa) - 1, len(pb) - 1
    cdf, acc = [], ARB(0)
    for v in pb:
        acc = acc + v
        cdf.append(acc)
    tot = ARB(0)
    for sa in range(na + 1):
        top = (sa * nb - 1) // na
        if top >= 0:
            tot = tot + pa[sa] * cdf[min(top, nb)]
    return tot


def largest(cs: list[po.Cell]) -> int:
    return max(range(len(cs)), key=lambda k: cs[k].N)


def certified(cells: dict[str, list[po.Cell]], a: str, b: str, t: str, c: Fraction,
              shift_a: int = 0, shift_b: int = 0) -> Any:
    """P(share_a > share_b) for theme t in ball arithmetic. shift_a and shift_b change the number of
    coded positives in the largest cell of a and of b (the one-code sensitivity analysis)."""
    i = THEMES.index(t)
    xa = [x.positives()[i] for x in cells[a]]
    xb_ = [x.positives()[i] for x in cells[b]]
    xa[largest(cells[a])] += shift_a
    xb_[largest(cells[b])] += shift_b
    return arb_prob_greater(arb_count_pmf(cells[a], xa, c), arb_count_pmf(cells[b], xb_, c))


big_cell = max((c for cs in CELLS.values() for c in cs), key=lambda c: c.N)
xb = big_cell.positives()[0]
arb_pmf = arb_bb(big_cell.N - big_cell.n, xb + HALF, big_cell.n - xb + HALF)
flt_pmf = po.betabinom_pmf(big_cell.N - big_cell.n, xb + 0.5, big_cell.n - xb + 0.5)
check("largest cell: module pmf lies within 1e-12 of the certified pmf",
      max(abs(float(u.mid()) - float(v)) + float(u.rad()) for u, v in zip(arb_pmf, flt_pmf, strict=True)) < 1e-12)

# The claims the paper makes by comparing a posterior probability with a threshold. Each row:
# (coding round, stratum a, stratum b, theme, prior constant, change in a, change in b, bounds), every
# bound being ("above" | "below", threshold). All are decided in ball arithmetic, not in floating point.
B6, B6_2, B4 = Fraction(119, 120), Fraction(239, 240), Fraction(79, 80)
N_PAIRS = math.comb(len(CELLS), 2)
B_ALL = 1 - Fraction(1, 20) / (2 * K * N_PAIRS)
check("Bonferroni levels: 1 - 0.05/6, 1 - 0.05/12, 1 - 0.05/4",
      (1 - Fraction(1, 20) / 6, 1 - Fraction(1, 20) / 12, 1 - Fraction(1, 20) / 4) == (B6, B6_2, B4))
check("six strata give 15 pairs and 180 one-sided contrasts; the level for all of them is 3599/3600",
      (len(CELLS), N_PAIRS, 2 * K * N_PAIRS, B_ALL) == (6, 15, 180, Fraction(3599, 3600))
      and len(RES["contrasts"]) * K == 180)
check("box level per coordinate and the union bound over 2K coordinates",
      1 - Fraction(1, 20) / (2 * K) == B6_2 and 2 * K * (1 - B6_2) == Fraction(1, 20)
      and abs(RES["method"]["box_level_per_coordinate"] - float(B6_2)) < 1e-15)
ONE, P95, P90 = Fraction(1), Fraction(19, 20), Fraction(9, 10)
PAL, ISR, GAZA, MEDIA, RIGHT, WEST = ("P3|scrape", "P2|scrape", "P1|scrape", "P2|media", "P2|open:gramgrin",
                                      "P3|open:wdj1995")
Claim = tuple[str, str, str, str, Fraction, int, int, tuple[tuple[str, Fraction], ...]]
CLAIMS: list[Claim] = [
    # T4, r/Palestine against r/Israel: the contrast the first draft singled out
    ("first", PAL, ISR, "T4", HALF, 0, 0, (("above", B4), ("below", B6))),
    ("first", PAL, ISR, "T4", ONE, 0, 0, (("above", P95), ("below", B4))),
    ("first", PAL, ISR, "T4", HALF, -1, 0, (("above", P95), ("below", B4))),
    ("first", PAL, ISR, "T4", HALF, 0, 1, (("above", P90), ("below", P95))),
    ("again", PAL, ISR, "T4", HALF, 0, 0, (("above", B6), ("below", B6_2))),
    ("again", PAL, ISR, "T4", ONE, 0, 0, (("above", B4), ("below", B6))),
    # T1, Gaza-side channel against Israeli media: the time-matched media comparison
    ("first", GAZA, MEDIA, "T1", HALF, 0, 0, (("above", B_ALL),)),
    ("first", GAZA, MEDIA, "T1", ONE, 0, 0, (("above", B6_2), ("below", B_ALL))),
    ("first", GAZA, MEDIA, "T1", HALF, -1, 0, (("above", B6_2), ("below", B_ALL))),
    ("first", GAZA, MEDIA, "T1", HALF, 0, 1, (("above", B6_2), ("below", B_ALL))),
    ("again", GAZA, MEDIA, "T1", HALF, 0, 0, (("above", B6_2), ("below", B_ALL))),
    ("again", GAZA, MEDIA, "T1", ONE, 0, 0, (("above", B6_2), ("below", B_ALL))),
    # T2, Gaza-side channel against Israeli media
    ("first", GAZA, MEDIA, "T2", HALF, 0, 0, (("above", P95), ("below", B4))),
    # the other contrasts with Israeli media that exceed 239/240 under the Jeffreys prior
    ("first", PAL, MEDIA, "T1", HALF, 0, 0, (("above", B_ALL),)),
    ("first", WEST, MEDIA, "T2", HALF, 0, 0, (("above", B_ALL),)),
    ("first", PAL, MEDIA, "T2", HALF, 0, 0, (("above", B6_2), ("below", B_ALL))),
    ("first", ISR, MEDIA, "T1", HALF, 0, 0, (("above", B6_2), ("below", B_ALL))),
    ("first", ISR, MEDIA, "T1", HALF, 0, 1, (("above", B6), ("below", B6_2))),
    ("first", RIGHT, MEDIA, "T2", HALF, 0, 0, (("above", B6), ("below", B6_2))),
    ("first", RIGHT, MEDIA, "T2", HALF, -1, 0, (("above", P95), ("below", B4))),
]
# T3, right-wing Israeli Telegram against every other stratum: above 0.95 and below 119/120 in round 1,
# and below 79/80 with second-round codes
for other in (GAZA, MEDIA, ISR, WEST, PAL):
    CLAIMS.append(("first", RIGHT, other, "T3", HALF, 0, 0, (("above", P95), ("below", B6))))
    CLAIMS.append(("again", RIGHT, other, "T3", HALF, 0, 0, (("above", P95), ("below", B4))))
KEY_OF = {(HALF, 0, 0): "p_gt0", (ONE, 0, 0): "p_gt0_uniform_prior",
          (HALF, -1, 0): "p_gt0_if_one_positive_fewer_in_a", (HALF, 0, 1): "p_gt0_if_one_positive_more_in_b"}
for which, s_a, s_b, th, prior_c, da, db, bounds in CLAIMS:
    cells_, res_ = (CELLS, RES) if which == "first" else (CELLS2, RES2)
    pr = certified(cells_, s_a, s_b, th, prior_c, da, db)
    for how, thr in bounds:
        thr_arb = ARB(thr.numerator) / thr.denominator
        check(f"certified ({which} codes): P({s_a} > {s_b} on {th}; prior c={prior_c}; changes {da:+d},{db:+d}) "
              f"is {how} {thr}", bool(pr > thr_arb) if how == "above" else bool(pr < thr_arb))
    field = KEY_OF[(prior_c, da, db)]
    reported = res_["contrasts"][f"{s_a} minus {s_b}"][th][field]
    check(f"reported {field} ({which} codes) for {s_a} minus {s_b} on {th} lies in the certified ball (6 decimals)",
          reported is not None and abs(float(pr.mid()) - reported) <= 5.1e-7 and float(pr.rad()) < 1e-30)

# Which contrasts exceed each level, under the Jeffreys prior and under every sensitivity reading.
# The paper lists them; the lists are fixed here so that a change in the results cannot pass silently.
def readings(a: str, b: str, t: str) -> list[float]:
    c1, c2 = RES["contrasts"][f"{a} minus {b}"][t], RES2["contrasts"][f"{a} minus {b}"][t]
    vals = [c1["p_gt0"], c1["p_gt0_uniform_prior"], c1["p_gt0_process_reading_bounds"][0],
            c1["p_gt0_if_one_positive_fewer_in_a"], c1["p_gt0_if_one_positive_more_in_b"],
            c2["p_gt0"], c2["p_gt0_uniform_prior"]]
    return [float(v) for v in vals if v is not None]


def exceeding(level: Fraction, robust: bool) -> set[tuple[str, str, str]]:
    out: set[tuple[str, str, str]] = set()
    for key, per in RES["contrasts"].items():
        a, b = key.split(" minus ")
        for t in THEMES:
            vals = readings(a, b, t)
            v = min(vals) if robust else vals[0]
            check(f"{key} {t}: not within 1e-5 of the level {level}", abs(v - float(level)) > 1e-5)
            if v > float(level):
                out.add((a, b, t))
    return out


ABOVE_B6_2 = {(PAL, MEDIA, "T1"), (WEST, MEDIA, "T2"), (GAZA, MEDIA, "T1"), (PAL, MEDIA, "T2"), (ISR, MEDIA, "T1")}
check("contrasts above 239/240 under the Jeffreys prior: the five listed, all against Israeli media",
      exceeding(B6_2, False) == ABOVE_B6_2)
check("contrasts above 119/120 under the Jeffreys prior: those five and one more",
      exceeding(B6, False) == ABOVE_B6_2 | {(RIGHT, MEDIA, "T2")})
check("contrasts above 239/240 under every reading: four of the five",
      exceeding(B6_2, True) == ABOVE_B6_2 - {(ISR, MEDIA, "T1")})
check("contrasts above the level for all 180: three under the Jeffreys prior, none under every reading",
      exceeding(B_ALL, False) == {(PAL, MEDIA, "T1"), (WEST, MEDIA, "T2"), (GAZA, MEDIA, "T1")}
      and exceeding(B_ALL, True) == set())


# ---------- Arb: the process reading of the headline contrast ----------
def arb_frac(x: Fraction) -> Any:
    return ARB(x.numerator) / x.denominator


def arb_reg_beta(z: Fraction, a: Fraction, b: Fraction) -> Any:
    """Regularised incomplete beta function I_z(a, b) as a ball of radius below 1e-25. Arb's evaluation
    loses all precision for some arguments (it returns a non-finite ball); the working precision is then
    doubled until the ball is tight. A ball computed at higher precision remains a valid enclosure."""
    if z <= 0:
        return ARB(0)
    if z >= 1:
        return ARB(1)
    keep = flint.ctx.prec
    try:
        while True:
            v = arb_frac(z).beta_lower(arb_frac(a), arb_frac(b), 1)
            if v.is_finite() and float(v.rad()) < 1e-25:
                return v
            if flint.ctx.prec >= 8192:
                raise ArithmeticError(f"no enclosure of I_z(a,b) at z={z}, a={a}, b={b}")
            flint.ctx.prec *= 2
    finally:
        flint.ctx.prec = keep


def same(x: Any, y: Any, rad: float = 1e-20) -> bool:
    """Two balls are finite, tight, and overlap. (A non-finite ball overlaps everything, so it is excluded.)"""
    return bool(x.is_finite()) and bool(y.is_finite()) and float(x.rad()) < rad and float(y.rad()) < rad and bool(x.overlaps(y))


z0 = Fraction(1, 4)
binom_sum = sum((math.comb(7, j) * z0 ** j * (1 - z0) ** (7 - j) for j in range(3, 8)), Fraction(0))
check("Arb I_z(a,b), integer case: I_{1/4}(3,5) equals the binomial tail in exact arithmetic",
      same(arb_reg_beta(z0, Fraction(3), Fraction(5)), arb_frac(binom_sum), 1e-40))
check("Arb I_z(a,b), argument order: I_z(1,2) = 1 - (1-z)^2 and I_z(2,1) = z^2 at z = 1/4",
      same(arb_reg_beta(z0, ONE, Fraction(2)), arb_frac(Fraction(7, 16)))
      and same(arb_reg_beta(z0, Fraction(2), ONE), arb_frac(Fraction(1, 16)))
      and not bool(arb_reg_beta(z0, ONE, Fraction(2)).overlaps(arb_frac(Fraction(1, 16)))))
z1 = Fraction(1, 3)
check("Arb I_z(1/2,1/2) = (2/pi) arcsin(sqrt z) at z = 1/3",
      same(arb_reg_beta(z1, HALF, HALF), arb_frac(z1).sqrt().asin() * 2 / ARB.pi()))
z2, a2_, b2_ = Fraction(1, 7), Fraction(9, 2), Fraction(53, 2)
check("Arb I_z(a,b) + I_{1-z}(b,a) = 1 for half-integer parameters",
      same(arb_reg_beta(z2, a2_, b2_) + arb_reg_beta(1 - z2, b2_, a2_), ARB(1)))
check("Arb I_z(1/2, 61/2) is enclosed where plain evaluation at 128 bits fails (z = 0.95)",
      same(arb_reg_beta(Fraction(19, 20), HALF, Fraction(61, 2)) + arb_reg_beta(Fraction(1, 20), Fraction(61, 2), HALF), ARB(1)))

LAT = 40_000   # a lattice ten times coarser than the module's, fine enough to decide the comparison with 79/80


def arb_lattice(cs: list[po.Cell], coded: list[int], c: Fraction, lattice: int) -> list[Any]:
    """Certified pmf of L = sum_k floor(w_k theta_k lattice), theta_k ~ Beta(x_k + c, n_k - x_k + c)
    independent, w_k = N_k / N. Then L / lattice <= sum_k w_k theta_k < (L + number of cells) / lattice."""
    tot = sum(cell.N for cell in cs)
    total = flint.arb_poly([ARB(1)])
    length = 1
    for cell, x in zip(cs, coded, strict=True):
        bins = -(-cell.N * lattice // tot)                      # ceil(w_k * lattice)
        prev, part = ARB(0), []
        for j in range(1, bins + 1):                             # P(w_k theta_k lattice < j)
            cur = arb_reg_beta(Fraction(j * tot, cell.N * lattice), x + c, cell.n - x + c)
            part.append(cur - prev)
            prev = cur
        total = total * flint.arb_poly(part)
        length += bins - 1
    return [total[k] for k in range(length)]


def arb_process(la: list[Any], ma: int, lb: list[Any], mb: int) -> tuple[Any, Any, Any]:
    """(lower, lower as the module computes it, upper) for P(pi_a > pi_b):
    P(L_a >= L_b + mb) and P(L_a > L_b + mb) from below, P(L_a + ma > L_b) from above."""
    cdf, acc = [], ARB(0)
    for v in lb:
        acc = acc + v
        cdf.append(acc)

    def below(k: int) -> Any:        # P(L_b <= k)
        return ARB(0) if k < 0 else cdf[min(k, len(cdf) - 1)]

    lo = lo_strict = hi = ARB(0)
    for i, v in enumerate(la):
        lo = lo + v * below(i - mb)
        lo_strict = lo_strict + v * below(i - mb - 1)
        hi = hi + v * below(i + ma - 1)
    return lo, lo_strict, hi


i4 = THEMES.index("T4")
xa4, xb4 = [x.positives()[i4] for x in CELLS[PAL]], [x.positives()[i4] for x in CELLS[ISR]]
la_arb, lb_arb = arb_lattice(CELLS[PAL], xa4, HALF, LAT), arb_lattice(CELLS[ISR], xb4, HALF, LAT)
check("process reading: certified lattice laws are finite and sum to 1",
      same(sum(la_arb, ARB(0)), ARB(1)) and same(sum(lb_arb, ARB(0)), ARB(1))
      and all(bool(v.is_finite()) for v in la_arb) and all(bool(v.is_finite()) for v in lb_arb))
p_lo, p_lo_strict, p_hi = arb_process(la_arb, len(CELLS[PAL]), lb_arb, len(CELLS[ISR]))
check("certified: the process reading of the T4 contrast is below 79/80", bool(p_hi < arb_frac(B4)))
check("certified: the process reading of the T4 contrast is above 0.987", bool(p_lo > arb_frac(Fraction(987, 1000))))
rep_lo, rep_hi = RES["contrasts"][f"{PAL} minus {ISR}"]["T4"]["p_gt0_process_reading_bounds"]
check("reported process-reading bounds are ordered, 6e-6 apart at most, and meet the certified bracket",
      rep_lo <= rep_hi <= rep_lo + 6.1e-6 and rep_lo <= float(p_hi.upper()) and float(p_lo.lower()) <= rep_hi)
mod_lo, mod_hi = po.process_prob_bounds(po.lattice_pmf(CELLS[PAL], xa4, 0.5, LAT), len(CELLS[PAL]),
                                         po.lattice_pmf(CELLS[ISR], xb4, 0.5, LAT), len(CELLS[ISR]))
check("module's process-reading bounds equal the certified ones on the same lattice (1e-9)",
      abs(mod_lo - float(p_lo_strict.mid())) < 1e-9 and abs(mod_hi - float(p_hi.mid())) < 1e-9)
check("every reported pair of process-reading bounds is ordered and lies in [0, 1]",
      all(0 <= per[t]["p_gt0_process_reading_bounds"][0] <= per[t]["p_gt0_process_reading_bounds"][1] <= 1
          for per in RES["contrasts"].values() for t in THEMES))

# ---------- Z3: integer threshold in prob_greater, for every ordered pair of frame sizes ----------
sizes = sorted({sum(c.N for c in cs) for cs in CELLS.values()})
sa: Any = z3.Int("sa")      # Any: the solver's operator overloads are not typed precisely enough for Pyright
sb: Any = z3.Int("sb")
z_ok = True
for na, nb in itertools.product(sizes, repeat=2):
    sol = z3.Solver()
    sol.add(sa >= 0, sa <= na, sb >= 0, sb <= nb, (sb * na < sa * nb) != (sb <= (sa * nb - 1) / na))
    z_ok = z_ok and sol.check() == z3.unsat
check("Z3: s_b N_a < s_a N_b iff s_b <= (s_a N_b - 1) div N_a, for all frame sizes", z_ok)
for na, nb in ((7, 5), (5, 7), (6, 6)):
    pa = np.random.default_rng(na).dirichlet(np.ones(na + 1))
    pb = np.random.default_rng(nb + 100).dirichlet(np.ones(nb + 1))
    brute = sum(pa[i] * pb[j] for i in range(na + 1) for j in range(nb + 1) if Fraction(i, na) > Fraction(j, nb))
    check(f"prob_greater equals brute force ({na},{nb})", abs(po.prob_greater(pa, pb) - brute) < 1e-12)
    grid = [Fraction(k, 20) - 1 for k in range(41)]
    ok = all(abs(po.diff_cdf(pa, pb, float(d))
                 - sum(pa[i] * pb[j] for i in range(na + 1) for j in range(nb + 1) if Fraction(i, na) - Fraction(j, nb) <= d)) < 1e-12
             for d in grid)
    check(f"diff_cdf equals brute force ({na},{nb})", ok)


# ---------- Fisher's exact test ----------
def fisher_brute(xa: int, na: int, xb_: int, nb: int) -> Fraction:
    t = xa + xb_
    hits = total = 0
    for comb in itertools.combinations(range(na + nb), t):
        total += 1
        hits += sum(1 for v in comb if v < na) >= xa
    return Fraction(hits, total)


check("Fisher 4/30 against 0/30 is C(30,4)/C(60,4) = 63/1121",
      po.fisher_one_sided(4, 30, 0, 30) == Fraction(math.comb(30, 4), math.comb(60, 4)) == Fraction(63, 1121))


@settings(max_examples=120, deadline=None)
@given(st.integers(1, 6), st.integers(1, 6), st.data())
def fisher_prop(na: int, nb: int, data: st.DataObject) -> None:
    xa = data.draw(st.integers(0, na))
    xb_ = data.draw(st.integers(0, nb))
    assert po.fisher_one_sided(xa, na, xb_, nb) == fisher_brute(xa, na, xb_, nb)


try:
    fisher_prop()
    check("Hypothesis: Fisher equals brute-force enumeration", True)
except AssertionError:
    check("Hypothesis: Fisher equals brute-force enumeration", False)
for key, per in RES["contrasts"].items():
    a, b = key.split(" minus ")
    ca, cb = max(CELLS[a], key=lambda c: c.N), max(CELLS[b], key=lambda c: c.N)
    ok = True
    for i, t in enumerate(THEMES):
        f = po.fisher_one_sided(ca.positives()[i], ca.n, cb.positives()[i], cb.n)
        ok = ok and per[t]["largest_cells"]["fisher_exact"] == f"{f.numerator}/{f.denominator}"
        ok = ok and per[t]["largest_cells"]["a"] == [ca.positives()[i], ca.n]
    check(f"reported Fisher values: {key}", ok)


# ---------- Hypothesis: divergence pieces ----------
unit = st.floats(0.0, 1.0, allow_nan=False)


@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(unit, unit), min_size=K, max_size=K))
def js_prop(pairs: list[tuple[float, float]]) -> None:
    p = np.array([[u for u, _ in pairs]])
    q = np.array([[v for _, v in pairs]])
    vec = po.binary_js_vec(p, q)[0]
    for (u, v), got in zip(pairs, vec, strict=True):
        assert abs(dv.binary_js(u, v) - float(got)) < 1e-12
    assert abs(dv.mean_binary_js([u for u, _ in pairs], [v for _, v in pairs]) - float(po.d_draws(p, q)[0])) < 1e-12


try:
    js_prop()
    check("Hypothesis: vectorised JS and D equal the scalar ones", True)
except AssertionError:
    check("Hypothesis: vectorised JS and D equal the scalar ones", False)
check("JS(0,1) = 1 bit and JS(p,p) = 0",
      abs(float(po.binary_js_vec(np.array([0.0]), np.array([1.0]))[0]) - 1) < 1e-15
      and float(po.binary_js_vec(np.array([0.3]), np.array([0.3]))[0]) == 0.0)


def boxes_of(s: str) -> list[tuple[float, float]]:
    n = RES["strata"][s]["frame_size"]
    return [(RES["strata"][s]["prevalence"][t]["box_counts"][0] / n, RES["strata"][s]["prevalence"][t]["box_counts"][1] / n)
            for t in THEMES]


@settings(max_examples=300, deadline=None)
@given(st.sampled_from(sorted(RES["pairs"])), st.lists(st.tuples(unit, unit), min_size=K, max_size=K))
def box_prop(pair: str, uv: list[tuple[float, float]]) -> None:
    a, b = pair.split(" vs ")
    ba, bb = boxes_of(a), boxes_of(b)
    x = [lo + u * (hi - lo) for (lo, hi), (u, _) in zip(ba, uv, strict=True)]
    y = [lo + v * (hi - lo) for (lo, hi), (_, v) in zip(bb, uv, strict=True)]
    d = dv.mean_binary_js(x, y)
    lo_, hi_ = dv.mean_binary_js_bounds(ba, bb)
    rl, rh = RES["pairs"][pair]["D_projection_interval"]
    assert lo_ - 1e-12 <= d <= hi_ + 1e-12 and rl - 1e-12 <= d <= rh + 1e-12


try:
    box_prop()
    check("Hypothesis: D at every sampled point of the box lies in the projection interval", True)
except AssertionError:
    check("Hypothesis: D at every sampled point of the box lies in the projection interval", False)
for pair, r in RES["pairs"].items():
    a, b = pair.split(" vs ")
    lo_, hi_ = dv.mean_binary_js_bounds(boxes_of(a), boxes_of(b))
    rl, rh = r["D_projection_interval"]
    check(f"{pair}: reported projection interval is the exact one rounded outward",
          rl <= lo_ + 1e-12 and rh >= hi_ - 1e-12 and lo_ - rl < 1.1e-5 and rh - hi_ < 1.1e-5)
    check(f"{pair}: the box holds at least 0.95 of the joint posterior, and so does the interval for D",
          r["box_joint_posterior_probability"] >= 0.95 and r["projection_interval_posterior_probability"] >= 0.95)
    check(f"{pair}: plug-in D", abs(r["D_at_design_weighted"] - dv.mean_binary_js(
        [RES["strata"][a]["prevalence"][t]["design_weighted"] for t in THEMES],
        [RES["strata"][b]["prevalence"][t]["design_weighted"] for t in THEMES])) < 1e-5)


# ---------- beartype and jaxtyping ----------
@jaxtyped(typechecker=beartype)
def shaped_d(a: Float[np.ndarray, "m k"], b: Float[np.ndarray, "m k"]) -> Float[np.ndarray, " m"]:
    return np.asarray(po.d_draws(a, b), dtype=np.float64)


@jaxtyped(typechecker=beartype)
def shaped_draws(cs: list[po.Cell], m: int) -> Float[np.ndarray, "m 6"]:
    return np.asarray(po.theme_draws(cs, m, np.random.default_rng(0)), dtype=np.float64)


first = CELLS[sorted(CELLS)[0]]
dr = shaped_draws(first, 500)
check("jaxtyping: draws have shape (m, 6) and lie in [0, 1]", dr.shape == (500, 6) and float(dr.min()) >= 0 and float(dr.max()) <= 1)
check("jaxtyping: D per draw has shape (m,)", shaped_d(dr, dr).shape == (500,))
try:
    shaped_d(dr, dr[:400])
    check("jaxtyping rejects mismatched shapes", False)
except Exception:
    check("jaxtyping rejects mismatched shapes", True)
try:
    not_an_int: Any = "4"
    beartype(po.fisher_one_sided)(not_an_int, 30, 0, 30)
    check("beartype rejects a str count", False)
except BeartypeException:
    check("beartype rejects a str count", True)

# ---------- recomputation from the committed sufficient statistics ----------
again = po.analyse(CELLS, int(RES["method"]["draws"]), int(RES["method"]["seed"]))
check("recomputed: per-stratum results identical", again["strata"] == RES["strata"])
check("recomputed: contrasts identical", again["contrasts"] == RES["contrasts"])
EXACT_PAIR = ("D_at_design_weighted", "sqrtD_at_design_weighted", "D_at_posterior_means", "sqrtD_at_posterior_means",
              "D_projection_interval", "sqrtD_projection_interval")
m_draws = int(RES["method"]["draws"])
ok_exact = ok_mc = True
for pair, r in RES["pairs"].items():
    g = again["pairs"][pair]
    ok_exact = ok_exact and all(g[k] == r[k] for k in EXACT_PAIR)
    ok_mc = ok_mc and abs(g["D_posterior_mean"] - r["D_posterior_mean"]) < 5e-4 \
        and abs(g["box_joint_posterior_probability"] - r["box_joint_posterior_probability"]) < 5e-3
check("recomputed: divergence point values and projection intervals identical", ok_exact)
check("recomputed: simulated summaries of D agree within Monte Carlo error", ok_mc)
ok_votes = True
for tri, r in RES["triples"].items():
    for k, v in r.items():
        se = math.sqrt(max(v * (1 - v), 1e-6) / m_draws)
        ok_votes = ok_votes and abs(again["triples"][tri][k] - v) <= 6 * se + 1e-4
    ok_votes = ok_votes and abs(sum(r.values()) - 1) < 2e-4
check("recomputed: odd-one-out shares agree within Monte Carlo error and sum to 1", ok_votes)
check("odd-one-out: no draw has a tie for the smallest D, so the order of comparison cannot matter",
      len(RES["triple_ties"]) == len(RES["triples"]) == math.comb(len(CELLS), 3) and not any(RES["triple_ties"].values())
      and not any(again["triple_ties"].values()))
again2 = po.analyse(CELLS2, 2000, int(RES2["method"]["seed"]))   # exact parts do not depend on the number of draws
check("recomputed with second-round codes: per-stratum results identical", again2["strata"] == RES2["strata"])
check("recomputed with second-round codes: contrasts identical", again2["contrasts"] == RES2["contrasts"])
check("second-round results use the method of the first", RES2["method"] == RES["method"])

# ---------- coverage study ----------
check("coverage study: thresholds are 0.95, 0.975, 79/80, 119/120, 239/240",
      COV["thresholds"] == {"0.95": 0.95, "0.975": 0.975, "79/80": 79 / 80, "119/120": 119 / 120, "239/240": 239 / 240}
      and COV["alpha"] == 0.05 and COV["themes"] == list(THEMES))
check("coverage study: four scenarios by two designs, 2000 replicates each",
      [(r["scenario"], r["design"]) for r in COV["runs"]] == [(sc, d) for sc in cp.SCENARIOS for d in cp.DESIGNS]
      and all(r["replicates"] == 2000 for r in COV["runs"]))


def true_share(profile: str) -> list[Fraction]:
    sizes = COV["cell_sizes"]
    out = []
    for i in range(K):
        counts = [Fraction(str(COV["profiles"][profile][k][i])) * sizes[k] for k in range(len(sizes))]
        assert all(v.denominator == 1 for v in counts)
        out.append(sum(counts, Fraction(0)) / sum(sizes))
    return out


for r in COV["runs"]:
    name = f"coverage {r['scenario']} | {r['design']}"
    t1, t2, t3 = (true_share(pf) for pf in r["profiles"])
    check(f"{name}: true shares follow from the profiles",
          r["true_share_first"] == [round(float(v), 5) for v in t1] and r["true_share_second"] == [round(float(v), 5) for v in t2])
    d12 = dv.mean_binary_js([float(v) for v in t1], [float(v) for v in t2])
    d13 = dv.mean_binary_js([float(v) for v in t1], [float(v) for v in t3])
    check(f"{name}: true D follows from the true shares",
          abs(r["true_D_first_second"] - d12) < 1e-6 and abs(r["odd_one_out"]["true_D"]["first_third"] - d13) < 1e-6)
    rates = r["rule_rate_second_above_first"]
    ok = True
    for prior in ("jeffreys", "uniform"):
        seq = [rates[prior][k]["any_theme"] for k in ("0.95", "0.975", "79/80", "119/120", "239/240")]
        ok = ok and seq == sorted(seq, reverse=True)
        ok = ok and all(rates[prior][k]["any_theme"] >= max(rates[prior][k]["per_theme"].values()) for k in rates[prior])
        ok = ok and all(rates[prior][k]["any_theme"] <= sum(rates[prior][k]["per_theme"].values()) + 1e-9 for k in rates[prior])
    check(f"{name}: rule rates fall as the threshold rises, and the any-theme rate lies between the largest "
          "per-theme rate and their sum", ok)
    check(f"{name}: odd-one-out shares sum to 1", abs(sum(r["odd_one_out"]["share_named_odd"].values()) - 1) < 1e-9)
short = cp.simulate("equal strata", "pilot (30 + 30 per stratum)", 150, 20, 1000, [cp.SEED, 0, 0])
full = COV["runs"][0]
ok = True
for t in THEMES:
    p_full = full["interval_coverage"][t]
    se = math.sqrt(max(p_full * (1 - p_full), 0.01) * (1 / 150 + 1 / 2000))
    ok = ok and abs(short["interval_coverage"][t] - p_full) <= 4 * se
    ok = ok and abs(short["interval_mean_width"][t] - full["interval_mean_width"][t]) < 0.02
check("coverage study: a 150-replicate rerun with the committed seed agrees within sampling error", ok)
check("coverage study: the rerun reproduces the synthetic population",
      short["true_share_first"] == full["true_share_first"] and short["true_D_first_second"] == full["true_D_first_second"])

print(f"PASS={PASS} FAIL={FAIL}")
sys.exit(1 if FAIL else 0)
