"""Published studies recomputed with the formulas of the paper, from the totals in replication_data.json.

Exact rational arithmetic throughout, except the likelihood fits, which use floating point: the Poisson fit
(sicily_step), the variances of the Nile (nile_variances, nile_filter) and the drift of its second model (nile_second_model).
Standard errors and Sobel's statistic are given as exact squares.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from beartype import beartype

import causal_core as cc

B = (0, 1)
Fit = dict[str, Fr]
DATA: dict[str, Any] = {k: v["data"] for k, v in json.loads(Path(__file__).with_name("replication_data.json").read_text()).items()}


@beartype
def solve(a: list[list[Fr]], b: list[Fr]) -> list[Fr]:
    """The solution of a x = b by exact elimination; raises StopIteration if a is singular."""
    n = len(a)
    m = [[*row, v] for row, v in zip(a, b)]
    for i in range(n):
        p = next(r for r in range(i, n) if m[r][i] != 0)
        m[i], m[p] = m[p], m[i]
        m[i] = [v / m[i][i] for v in m[i]]
        for r in range(n):
            if r != i and m[r][i] != 0:
                f = m[r][i]
                m[r] = [u - f * v for u, v in zip(m[r], m[i])]
    return [row[n] for row in m]


@beartype
def fit(totals: dict[str, Any], regressors: list[str], outcome: str) -> Fit:
    """Least-squares coefficients from the sums of products of the columns (the normal equations)."""
    place = {name: i for i, name in enumerate(totals["names"])}

    def s(p: str, q: str) -> Fr:
        i, j = sorted((place[p], place[q]), reverse=True)
        return Fr(totals["gram"][i][j])

    return dict(zip(regressors, solve([[s(p, q) for q in regressors] for p in regressors], [s(p, outcome) for p in regressors])))


# differences in differences and triple differences (Theorems on the mixed difference and the box)
@beartype
def wage_mean(cell: str) -> Fr:
    c = DATA["wage"]["cells"][cell]
    return Fr(c["sum"]) / Fr(c["n"])


@beartype
def wage_variance(cell: str) -> Fr:
    """Square of the standard error of a cell mean."""
    c = DATA["wage"]["cells"][cell]
    n = int(c["n"])
    return (Fr(c["squares"]) - Fr(c["sum"]) ** 2 / n) / (n - 1) / n


@beartype
def wage_difference(first: str = "PA", second: str = "NJ") -> Fr:
    return Fr(cc.mixed_difference(lambda g, t: wage_mean(f"{g} {t}"), first, second, "before", "after"))


# Card and Krueger (1994), Table 3, rows 1 to 5, columns (i) to (viii)
WAGE_PRINTED = ("23.33 20.44 -2.89 19.56 20.08 22.25 -2.69 -2.17", "21.17 21.03 -0.14 20.88 20.96 20.21 0.67 0.75",
                "-2.16 0.59 2.76 1.32 0.87 -2.04 3.36 2.91", "-2.28 0.47 2.75 1.21 0.71 -2.16 3.36 2.87", "-2.28 0.23 2.51 0.90 0.49 -2.39 3.29 2.88")


@beartype
def wage_table() -> list[list[Fr]]:
    """The same 40 entries from the restaurant records."""
    m = wage_mean
    rows: tuple[Callable[[str], Fr], ...] = (lambda g: m(f"{g} before"), lambda g: m(f"{g} after"), lambda g: m(f"{g} after") - m(f"{g} before"), lambda g: m(f"{g} change"),
            lambda g: m(f"{g} change, closed as zero"))
    out = []
    for row in rows:
        pa, nj, low, middle, high = (row(g) for g in ("PA", "NJ", "NJ low", "NJ middle", "NJ high"))
        out.append([pa, nj, nj - pa, low, middle, high, low - high, middle - high])
    return out


# Gruber (1994), Table 3: mean log wage by (treated group, state with mandate, after)
MANDATE = {(1, 1, 1): "1.513", (1, 1, 0): "1.547", (1, 0, 1): "1.397", (1, 0, 0): "1.369",
           (0, 1, 1): "1.748", (0, 1, 0): "1.759", (0, 0, 1): "1.627", (0, 0, 0): "1.630"}


@beartype
def corner_sum(m: dict[Any, Any]) -> Fr:
    return sum(((-1) ** (len(c) - sum(c)) * Fr(v) for c, v in m.items()), Fr(0))


# jumps and kinks
@beartype
def house(outcome: str = "next", degree: int = 4) -> tuple[Fit, Fit]:
    """Polynomial fits left and right of a tied race; the constant terms are the two one-sided limits."""
    xs = [f"x{k}" for k in range(degree + 1)]
    return fit(DATA["house"]["left"], xs, outcome), fit(DATA["house"]["right"], xs, outcome)


@beartype
def house_jump(outcome: str = "next", degree: int = 4) -> Fr:
    left, right = house(outcome, degree)
    return right["x0"] - left["x0"]


@beartype
def kink(outcome: str, width: str, degree: int, ramp: str = "ramp") -> Fit:
    """`ramp` is the out-migration beyond the threshold; `whole ramp` is the same with the rate rounded to a whole percent."""
    totals = DATA["kink"][width]
    years = [n for n in totals["names"] if n.startswith("year") and Fr(totals["gram"][totals["names"].index(n)][totals["names"].index(n)]) > 0]
    return fit(totals, [ramp, *(f"m{k}" for k in range(1, degree + 1)), *years], outcome)


@beartype
def kink_ratio(width: str, degree: int, ramp: str = "ramp") -> Fr:
    return kink("admin", width, degree, ramp)[ramp] / kink("grants", width, degree, ramp)[ramp]


# an instrument in a trial with refusals: Balke and Pearl (1997), Table 1, deaths and survivors by (offered, taken)
SUPPLEMENT = {(0, 0): (74, 11514), (1, 0): (34, 2385), (1, 1): (12, 9663)}


@beartype
def supplement() -> tuple[Fr, Fr, Fr]:
    """Difference in deaths, difference in take-up, and minus their ratio."""
    deaths, size = ([sum(f(v) for (z, _), v in SUPPLEMENT.items() if z == g) for g in B] for f in (lambda v: v[0], sum))
    fall = Fr(deaths[0], size[0]) - Fr(deaths[1], size[1])
    taken = Fr(sum(SUPPLEMENT[1, 1]), size[1])
    return fall, taken, fall / taken


# interrupted series
@beartype
def sicily_rate(year: int) -> Fr:
    """Hospital admissions per 100,000 person-years of the age-standardized population."""
    rows = [r for r in DATA["sicily"] if r[0] == str(year)]
    return 100000 * sum((Fr(r[2]) for r in rows), Fr(0)) / sum((Fr(r[5]) for r in rows), Fr(0))


@beartype
def sicily_step() -> tuple[float, float, list[float]]:
    """Poisson regression of admissions on a line and a step: rate ratio of the step, its standard error on the log scale, coefficients."""
    t = np.array([[float(v) for v in r[2:]] for r in DATA["sicily"]])
    y, x, off = t[:, 0], np.c_[np.ones(len(t)), t[:, 2], t[:, 1]], np.log(t[:, 3])
    b = np.array([math.log(y.sum() / t[:, 3].sum()), 0.0, 0.0])
    for _ in range(40):
        mu = np.exp(off + x @ b)
        b = b + np.linalg.solve(x.T @ (x * mu[:, None]), x.T @ (y - mu))
    mu = np.exp(off + x @ b)
    error = math.sqrt(np.linalg.inv(x.T @ (x * mu[:, None]))[1, 1])
    return math.exp(b[1]), error, [float(v) for v in b]


@beartype
def nile_step() -> tuple[Fr, Fr, Fr]:
    """Level before 1899, jump of level in 1899, and the pulse in 1913."""
    flow = {int(t): Fr(v) for t, v in DATA["nile"]}
    before = [v for t, v in flow.items() if t < 1899]
    after = [v for t, v in flow.items() if t >= 1899 and t != 1913]
    low, high = sum(after) / Fr(len(after)), sum(before) / Fr(len(before))
    return high, low - high, flow[1913] - low


# a hidden state as memory
@beartype
def nile_filter(seen: float, hidden: float) -> tuple[float, list[float], float]:
    """Hidden level plus noise: minus the log likelihood, one-step forecasts, and the limit of the gain."""
    y = [float(v) for _, v in DATA["nile"]]
    guess, spread, loss, forecasts, gain = y[0], seen + hidden, 0.0, [math.nan], 0.0
    for v in y[1:]:
        total = spread + seen
        forecasts.append(guess)
        loss += 0.5 * (math.log(2 * math.pi * total) + (v - guess) ** 2 / total)
        gain = spread / total
        guess, spread = guess + gain * (v - guess), spread * (1 - gain) + hidden
    return loss, [*forecasts, guess], gain


@beartype
def nile_variances() -> tuple[float, float]:
    from scipy import optimize

    minimize: Callable[..., Any] = optimize.minimize
    best = minimize(lambda p: nile_filter(math.exp(p[0]), math.exp(p[1]))[0], [9.0, 7.0], method="Nelder-Mead",
                    options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 9000})
    return math.exp(best.x[0]), math.exp(best.x[1])


@beartype
def nile_second_model() -> tuple[Fr, float, float]:
    """The level with a step in 1899 and a pulse in 1913: the residual sum of squares without drift, and the ratio of the
    drift variance to the noise variance that maximizes the restricted and the ordinary likelihood, on a grid from 0 to 10."""
    level, jump, pulse = nile_step()
    rest = sum(((Fr(v) - level - (jump if int(t) >= 1899 else 0) - (pulse if int(t) == 1913 else 0)) ** 2 for t, v in DATA["nile"]), Fr(0))
    years, y = np.array([int(t) for t, _ in DATA["nile"]]), np.array([float(v) for _, v in DATA["nile"]])
    x = np.column_stack([np.ones(len(y)), years >= 1899, years == 1913]).astype(float)
    order = np.arange(1, len(y) + 1)
    walk = np.minimum.outer(order, order).astype(float)

    def loss(ratio: float, restricted: bool) -> float:
        root = np.linalg.cholesky(np.eye(len(y)) + ratio * walk)
        a, b = np.linalg.solve(root, x), np.linalg.solve(root, y)
        miss = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
        free = len(y) - x.shape[1] if restricted else len(y)
        extra = np.linalg.slogdet(a.T @ a)[1] if restricted else 0.0
        return float(free * np.log(miss @ miss) + 2 * np.log(np.diag(root)).sum() + extra)

    grid = [0.0, *(10 ** (k / 20) for k in range(-160, 21))]
    return rest, min(grid, key=lambda q: loss(q, True)), min(grid, key=lambda q: loss(q, False))


# treatments over time: the linear version of the two-time formula
@beartype
def plow() -> tuple[Fr, Fr, Fr]:
    """Total effect; income held at its mean without regard to what lies between; the two-time formula."""
    d = DATA["plow"]
    base, between, income = ["one", "plow", *d["base"]], d["between"], d["income terms"]
    total = fit(d["total"], base, "women_politics")["plow"]
    ignoring = fit(d["income"], [*base, *income], "women_politics")["plow"]
    second = fit(d["complete"], [*base, *between, *income], "women_politics")
    # remove the part of the outcome due to income, then regress on the treatment and the starting variables;
    # least squares is linear in the outcome, so the removal can be done on coefficients
    direct = fit(d["income"], base, "women_politics")["plow"] - sum(
        (second[c] * fit(d["income"], base, c)["plow"] for c in income), Fr(0))
    return total, ignoring, direct


@beartype
def plow_without() -> tuple[Fr, Fr]:
    """Income held at its mean, Z ignored: on the complete cases, and with the two samples of the printed formula value."""
    d = DATA["plow"]
    base, income = ["one", "plow", *d["base"]], d["income terms"]
    second = fit(d["complete"], [*base, *income], "women_politics")
    return second["plow"], fit(d["income"], base, "women_politics")["plow"] - sum(
        (second[c] * fit(d["income"], base, c)["plow"] for c in income), Fr(0))


@beartype
def plow_plug_in() -> tuple[Fr, Fr]:
    """On the complete cases: the two-time formula with linear kernels, written as a plug-in and as sequential fits."""
    d = DATA["plow"]
    base, between, income, t = ["one", "plow", *d["base"]], d["between"], d["income terms"], d["complete"]
    second = fit(t, [*base, *between, *income], "women_politics")
    plug_in = second["plow"] + sum((second[z] * fit(t, base, z)["plow"] for z in between), Fr(0))
    sequential = fit(t, base, "women_politics")["plow"] - sum((second[c] * fit(t, base, c)["plow"] for c in income), Fr(0))
    return plug_in, sequential


# the front door
@beartype
def pain(years: int) -> tuple[list[Fr], list[Fr]]:
    """Risk of death without and with chronic pain: as observed, and by the front-door formula through opioids."""
    cells = {(x, m, y): n for x, m, y, n in DATA["pain"][str(years)]}
    size = sum(cells.values())
    law: cc.Law = {k: Fr(n, size) for k, n in cells.items()}
    return [cc.conditional(law, {2: 1}, {0: x}) for x in B], [cc.frontdoor(law, x, 1) for x in B]


@beartype
def odds_ratio(risk: list[Fr]) -> Fr:
    return risk[1] / (1 - risk[1]) * (1 - risk[0]) / risk[0]


# instruments
@beartype
def family(outcome: str) -> tuple[Fr, Fr, Fr]:
    """Difference in take-up, difference in outcome, and their ratio, between mothers of same-sex and mixed pairs."""
    d = DATA["family"]

    def gap(v: str) -> Fr:
        return Fr(d["same sex"][v], d["same sex"]["mothers"]) - Fr(d["different sex"][v], d["different sex"]["mothers"])

    return gap("more than two children"), gap(outcome), gap(outcome) / gap("more than two children")


# the variables that the authors' program angev80.sas holds fixed
MOTHER = ["age", "age at first birth", "first a boy", "second a boy", "Black", "Hispanic", "other race"]


# Tables 5 and 7, column 2, of the 1998 article, read in a reproduction because the article itself was not available:
# the difference with a same-sex pair, the plain ratio and the ratio with seven more variables held fixed
JOURNAL_TAKE_UP = "0.0600"
JOURNAL = {"worked": ("-0.0080", "-0.133", "-0.120"), "weeks": ("-0.3826", "-6.38", "-5.66"), "hours": ("-0.3110", "-5.18", "-4.59")}


@beartype
def family_adjusted(outcome: str) -> tuple[Fr, Fr]:
    """The same with these variables in both fits: the coefficient of same-sex pairs on take-up, and the ratio of the two coefficients."""
    totals = DATA["family"]["adjusted"]
    taken, moved = (fit(totals, ["one", "same sex", *MOTHER], v)["same sex"] for v in ("more than two children", outcome))
    return taken, moved / taken


# mediation
@beartype
def framing(x: int, xp: int) -> Fr:
    """E(x, x'): mean opinion under treatment x with the mediator distributed as under x'."""
    count = {(t, m): n for t, m, n, _ in DATA["framing"]["cells"]}
    total = {(t, m): s for t, m, _, s in DATA["framing"]["cells"]}
    size = sum(n for (t, _), n in count.items() if t == xp)
    return sum((Fr(total[x, m], count[x, m]) * Fr(count[xp, m], size) for m in (3, 4, 5, 6)), Fr(0))


@beartype
def framing_variance() -> Fr:
    """Square of the standard error of the total effect, the difference of the two mean opinions."""
    variance = Fr(0)
    for t in B:
        n, s = (sum(c[k] for c in DATA["framing"]["cells"] if c[0] == t) for k in (2, 3))
        variance += (DATA["framing"]["squares"][t] - Fr(s * s, n)) / (n - 1) / n
    return variance


# coefficients and standard errors as printed: a, its error, b, its error
PRINTED_PATHS = {
    "politics": ("0.2106", "0.0473", "0.1052", "0.0983"), "people": ("0.2281", "0.0477", "0.3489", "0.0954"),
    "performance": ("0.1710", "0.0606", "0.0332", "0.0783"), "achievement values": ("0.2916", "0.0462", "-0.0963", "0.0088"),
}


@beartype
def ratios(name: str) -> tuple[Fr, Fr]:
    a, s, b, r = map(Fr, PRINTED_PATHS[name])
    return a / s, b / r


# the ratios of the first three as printed, with 139 and 136 degrees of freedom (141 people)
PRINTED_RATIOS = {"politics": ("4.4571", "1.0705"), "people": ("4.7860", "3.6577"), "performance": ("2.8245", "0.4245")}


# the direct path and the total effect as printed by the same source
PRINTED_DIRECT, PRINTED_TOTAL = "0.1057", "0.2131"


@beartype
def routes() -> dict[str, Fr]:
    """Strength of each of the four routes from helpful colleagues to job satisfaction, from the printed coefficients."""
    out = {"direct": Fr(PRINTED_DIRECT)}
    for name in PRINTED_RATIOS:
        a, _, b, _ = map(Fr, PRINTED_PATHS[name])
        out[name] = a * b
    return out


# Alwin and Hauser (1975), Table 2: arrows into each variable from the variables before it, equations (1), (3) and (6),
# and the total effects, equations (2), (4) and (5)
LADDER = ("father's occupation", "father's schooling", "siblings", "schooling", "occupation", "income")
PRINTED_ARROWS = {"schooling": ("0.2781", "0.1985", "-0.2053"),
                  "occupation": ("0.1266", "0.0074", "-0.0540", "0.5668"),
                  "income": ("0.0492", "0.0494", "-0.0200", "0.1193", "0.3247")}
PRINTED_LADDER_TOTALS = {"occupation": ("0.2842", "0.1199", "-0.1703"), "income": ("0.1746", "0.1120", "-0.0998", "0.3033")}
Arrows = dict[tuple[str, str], Fr]


@beartype
def ladder() -> Arrows:
    return {(source, target): Fr(v) for target, line in PRINTED_ARROWS.items() for source, v in zip(LADDER, line)}


@beartype
def ladder_routes(source: str, target: str, arrows: Arrows) -> dict[tuple[str, ...], Fr]:
    """Every route from source to target, by the variables it passes, with the product of its arrows."""
    if source == target:
        return {(): Fr(1)}
    return {(*way, middle) if middle != source else way: strength * arrow for (middle, end), arrow in arrows.items() if end == target
            for way, strength in ladder_routes(source, middle, arrows).items()}


@beartype
def ladder_total(source: str, target: str, arrows: Arrows) -> Fr:
    return sum(ladder_routes(source, target, arrows).values(), Fr(0))


@beartype
def ladder_range(source: str, target: str) -> tuple[Fr, Fr]:
    """Range of the total over the rounding of the printed arrows. The sum is linear in each arrow, so its extremes lie at the corners."""
    inside = LADDER[LADDER.index(source):LADDER.index(target) + 1]
    arrows = {k: v for k, v in ladder().items() if k[0] in inside and k[1] in inside}
    corners = [ladder_total(source, target, {k: v + sign * Fr(1, 20000) for (k, v), sign in zip(arrows.items(), signs)})
               for signs in product((-1, 1), repeat=len(arrows))]
    return min(corners), max(corners)


@beartype
def sobel_range(name: str, divisor: int) -> tuple[Fr, Fr]:
    """Range of the square of Sobel's statistic over the rounding of the printed ratios, both residual variances divided by divisor."""
    out = []
    for h in (-Fr(1, 20000), Fr(1, 20000)):
        a, b = ((Fr(t) + h) ** 2 * Fr(divisor, free) for t, free in zip(PRINTED_RATIOS[name], (139, 136)))
        out.append(1 / (1 / a + 1 / b))
    return out[0], out[1]


@beartype
def sobel_square(name: str) -> Fr:
    """Square of Sobel's statistic."""
    ta, tb = ratios(name)
    return 1 / (1 / ta**2 + 1 / tb**2)


@beartype
def sobel(name: str) -> float:
    """The statistic itself, in floating point, for the figure."""
    ta, tb = ratios(name)
    return math.copysign(math.sqrt(sobel_square(name)), ta * tb)


# a noisy gate
@beartype
def markets() -> list[dict[str, Any]]:
    """Dreber et al. (2015): a market price q is the predicted share of successful replications, q = p1 b1 + (1 - p1)/20."""
    alpha, out = Fr(1, 20), []
    for r in DATA["gate"]:
        price, power, again = Fr(r["Market price"]) / 100, Fr(r["Original power"]), Fr(r["Replication power"])
        if "*" in r["Study no."]:  # this original reported no effect; the source treats it separately
            continue
        after = (price - alpha) / (again - alpha)
        before = after * alpha / (after * alpha + (1 - after) * power)
        out.append({"study": r["Study no."], "power": power, "before": before, "after": after, "replicated": r["Replicated"],
                    "false share": cc.false_share(alpha, power, before), "printed": (r["p0"], r["p1"])})
    return out


# legal causation: what two risks allow in one case

# Cook v. United States, 545 F. Supp. 306: cases per million vaccinated people per week, 13 to 18 weeks after a swine flu
# vaccination (p. 311), and seven estimates of the rate without vaccination (p. 315, note 3)
COOK_DONE = "0.79"
COOK_DUE = {"Nathanson": "0.19", "Schonberger": "0.22", "Bear": "0.24", "Hugg": "0.29", "Nelson": "0.31", "Breman": "0.37", "Kurland": "0.44"}
# Manko v. United States, 636 F. Supp. 1419, pp. 1436-1437: cases 11 to 16 weeks after vaccination, observed and expected
MANKO = ("29", "7.449")
# the same opinion, p. 1437 and note 12: the printed ratio, the factor for a viral illness, and the ratio the judge used
MANKO_ADJUSTED = ("3.89", "0.873", "3.396")
# Breman and Hayner (1984), abstract: cases per million person-weeks, vaccinated within six weeks and not vaccinated
MICHIGAN = ("2.31", "0.36")
# Bresalier et al. (2005), abstract: events, patients and patient-years, with the drug and with the placebo
APPROVE = ((46, 1287, 3059), (26, 1299, 3327))
# printed risk ratios with their 95 percent intervals: Lyon et al. (1979), Bresalier et al. (2005), Mukherjee et al. (2001),
# and, without an interval, Selikoff et al. (1979) as quoted in Landrigan v. Celotex Corp., 605 A.2d 1079, and the heart
# attacks of Mukherjee et al.'s first trial as told in Merck & Co. v. Garza, 347 S.W.3d 256, 266
PRINTED_RISK_RATIOS = {"fallout": ("2.44", "1.18", "5.02"), "placebo": ("1.92", "1.19", "3.11"),
                       "naproxen": ("2.38", "1.39", "4.00"), "heart attacks": ("5",), "asbestos": ("1.55",)}


@beartype
def least_share(ratio: Fr) -> Fr:
    """The least share of but-for cases among the harmed that a risk ratio allows."""
    return max(Fr(0), 1 - 1 / ratio)


@beartype
def approve_ratios() -> tuple[Fr, Fr]:
    """The risk ratio per patient-year, as printed, and per patient."""
    (a, n, t), (b, m, u) = APPROVE
    return Fr(a, t) / Fr(b, u), Fr(a, n) / Fr(b, m)


# Migliorini v. United States, 521 F. Supp. 1210, 1218: "Percent chance that GBS was caused by vaccination" by week after
# vaccination, from the testimony of the national study's author; a pair is a range; weeks 11 and 12 are "No relation because
# increased risk disappears."
WEEKS_STUDY: dict[int, tuple[str, str]] = {
    1: ("79.0", "79.0"), 2: ("92.2", "92.2"), 3: ("93.5", "93.5"), 4: ("82.0", "82.0"), 5: ("75.6", "75.6"), 6: ("52.0", "52.0"),
    7: ("61.5", "75.0"), 8: ("56.5", "57.0"), 9: ("48.7", "49.0"), 10: ("46.5", "46.5"), 11: ("0", "0"), 12: ("0", "0")}
# Varga v. United States, 566 F. Supp. 987, 992: relative risks by weeks after vaccination, revised table of the plaintiff's
# expert; page 996, note 11: the last one if six challenged cases are left out
WEEKS_PLAINTIFF: dict[tuple[int, int], str] = {
    (1, 1): "4.60", (2, 2): "12.50", (3, 3): "16.30", (4, 4): "6.79", (5, 5): "5.13", (6, 7): "3.25", (8, 10): "3.08", (11, 16): "3.24"}
WEEKS_CHALLENGED = "2.61"
# Perkins v. Texas & New Orleans R.R., 243 La. 829, 833-836: miles per hour driven and allowed, feet needed to stop from the
# first speed, and the witnesses' distances in feet from the train to the crossing when the car came into view
PERKINS_SPEEDS, PERKINS_STOP, PERKINS_SEEN = (37, 25), 1250, (60, 40, 30)


@beartype
def stopping(feet: int, from_speed: int, to_speed: int) -> Fr:
    """Feet needed to stop from another speed if the braking force is the same: the square of the ratio of the speeds."""
    return Fr(feet) * Fr(to_speed, from_speed) ** 2


@beartype
def seconds(feet: int, miles_per_hour: int) -> Fr:
    """Time to cover a distance at a constant speed; a mile has 5280 feet and an hour 3600 seconds."""
    return Fr(feet * 3600, miles_per_hour * 5280)


# United States v. Fatico, 458 F. Supp. 388, 410: ten judges on what a standard of proof means, in percent; a pair is a range,
# None is no number, and the plus sign that follows some of the numbers in print is left out
JUDGES: dict[str, tuple[tuple[str, str] | None, ...]] = {
    "preponderance": (("50", "50"), ("50", "50"), ("50", "50"), ("51", "51"), ("50", "50"), ("50", "50"), ("50", "50"),
                      ("50.1", "50.1"), ("50", "50"), ("51", "51")),
    "clear and convincing": (("60", "70"), ("67", "67"), ("60", "60"), ("65", "65"), None, ("70", "70"), ("70", "70"),
                             ("75", "75"), ("60", "60"), None),
    "clear, unequivocal and convincing": (("65", "75"), ("70", "70"), ("70", "70"), ("67", "67"), None, ("70", "70"),
                                          ("80", "80"), ("75", "75"), ("90", "90"), None),
    "beyond a reasonable doubt": (("80", "80"), ("76", "76"), ("85", "85"), ("90", "90"), ("90", "90"), ("85", "85"),
                                  ("95", "95"), ("85", "85"), ("85", "85"), None),
}
