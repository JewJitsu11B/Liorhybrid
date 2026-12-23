"""Compare the recomputed results with the numbers printed in the original publications, and pin the values that the paper
quotes and draws. The least-squares routine is tested on made-up columns; no made-up number enters any result.

Prints PASS/FAIL counts. A known disagreement is checked as such: the value found, and the fact that it differs.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction as Fr
from pathlib import Path
from typing import Any

import numpy as np
import pint

sys.path.insert(0, str(Path(__file__).resolve().parent))

import causal_core as cc
import legal as lg
import linear_paths as lp
import replications as rp

passed = failed = 0


def check(name: str, ok: bool) -> None:
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
        print("FAIL", name)


def prints(value: Fr | float, text: str) -> bool:
    """Does value, rounded to the number of decimals of text, give text? Exact halves may go either way."""
    return abs(Fr(value) - Fr(text)) <= Fr(1, 2 * 10 ** len(text.partition(".")[2]))


def differs(name: str, value: Fr | float, found: str, printed: str) -> None:
    check(f"{name}: found", prints(value, found))
    check(f"{name}: differs from print", not prints(value, printed))


def prints_root(square: Fr, text: str) -> bool:
    """Does the positive square root of square, rounded to the number of decimals of text, give text? Decided by squares."""
    half = Fr(1, 2 * 10 ** len(text.partition(".")[2]))
    return (Fr(text) - half) ** 2 <= square <= (Fr(text) + half) ** 2


def arithmetic() -> None:
    """The exact normal equations against a floating-point least-squares routine, on made-up columns."""
    rng = np.random.default_rng(20261222)
    for _ in range(20):
        table = rng.integers(-50, 50, size=(30, 4))
        names = ["a", "b", "c", "y"]
        gram = [[str(int(v)) for v in row] for row in table.T @ table]
        exact = rp.fit({"names": names, "gram": gram}, names[:3], "y")
        approx = np.linalg.lstsq(table[:, :3].astype(float), table[:, 3].astype(float), rcond=None)[0]
        check("least squares", all(abs(float(exact[n]) - v) < 1e-9 for n, v in zip(names, approx)))
        t = {"names": names, "gram": gram}
        through = sum((rp.fit(t, ["a"], m)["a"] * exact[m] for m in ("b", "c")), Fr(0))
        check("least squares: slope on a alone = direct + products", rp.fit(t, ["a"], "y")["a"] == exact["a"] + through)
        b, c = rp.fit(t, ["a"], "b"), rp.fit(t, ["a", "b"], "c")  # a chain: a before b before c before y
        chain = exact["a"] + b["a"] * exact["b"] + c["a"] * exact["c"] + b["a"] * c["b"] * exact["c"]
        check("least squares: slope on a alone = sum over the four routes of a chain", rp.fit(t, ["a"], "y")["a"] == chain)


def tracing() -> None:
    """A published total effect as a sum over routes, by the printed products and by the matrix sum of the path-tracing theorem."""
    found = rp.routes()
    check("routes: printed products", all(prints(found[n], t) for n, t in (("politics", "0.0222"), ("people", "0.0796"), ("performance", "0.0057"))))
    total = sum(found.values(), Fr(0))
    check("routes: total", total == Fr("0.21311641") and prints(total, rp.PRINTED_TOTAL) and prints(total - found["direct"], "0.1074"))
    unit = 10**4  # arrows in units of 1/10000; the direct arrow in units of 1/10000 squared, so that every route has the same unit
    arrows = np.zeros((5, 5), dtype=np.int64)
    for i, name in enumerate(rp.PRINTED_RATIOS, 1):
        arrows[i, 0], arrows[4, i] = (int(Fr(rp.PRINTED_PATHS[name][k]) * unit) for k in (0, 2))
    arrows[4, 0] = int(found["direct"] * unit**2)
    check("routes: matrix sum and list of routes", int(lp.total_effects(arrows)[4, 0]) == lp.effect_by_paths(arrows, 0, 4) == total * unit**2)


def climbing() -> None:
    """Fathers and sons: seven printed totals against the sums over routes, within the rounding of the printed arrows."""
    arrows, half, first = rp.ladder(), Fr(1, 20000), rp.LADDER[0]
    for target, line in rp.PRINTED_LADDER_TOTALS.items():
        for source, text in zip(rp.LADDER, line):
            low, high = rp.ladder_range(source, target)
            check(f"routes: {source} to {target}", low < rp.ladder_total(source, target, arrows) < high and low <= Fr(text) + half and high >= Fr(text) - half)
    ways = rp.ladder_routes(first, "income", arrows)
    alone, job, both = ways[("schooling",)], ways[("occupation",)], ways[("schooling", "occupation")]
    check("routes: four, with one, two, two and three steps", sorted(len(w) + 1 for w in ways) == [1, 2, 2, 3] and ways[()] == Fr("0.0492"))
    total = sum(ways.values(), Fr(0))
    low, high = rp.ladder_range(first, "income")
    check("routes: total from father's occupation to income", total == Fr("0.174665862876") and prints(low, "0.17455") and prints(high, "0.17478"))
    low, high = rp.ladder_range("siblings", "income")
    check("routes: range with negative arrows", prints(low, "-0.09991") and prints(high, "-0.09971"))
    check("routes: the printed total quoted in the text", rp.PRINTED_LADDER_TOTALS["income"][0] == "0.1746")
    check("routes: the article's own split", prints(job, "0.0411") and prints(both, "0.0512"))
    differs("routes: through schooling alone", alone, "0.0332", "0.0331")
    rank: dict[str, int] = dict(zip(rp.LADDER, (0, 0, 0, 1, 2, 3)))  # an arrow that climbs k ranks is stored in units of 10^(-4k), so routes can be added
    a = np.zeros((6, 6), dtype=np.int64)
    for (source, target), v in arrows.items():
        a[rp.LADDER.index(target), rp.LADDER.index(source)] = int(v * 10 ** (4 * (rank[target] - rank[source])))
    check("routes: entries of B, B^2, B^3", [int(m[5, 0]) for m in (a, a @ a, a @ a @ a)] == [v * 10**12 for v in (ways[()], alone + job, both)])
    check("routes: matrix sum and list of routes, chain", int(lp.total_effects(a)[5, 0]) == lp.effect_by_paths(a, 0, 5) == total * 10**12)


def differences() -> None:
    m = rp.wage_mean
    for cell, mean, error in (("PA before", "23.33", "1.35"), ("PA after", "21.17", "0.94"), ("NJ before", "20.44", "0.51"), ("NJ after", "21.03", "0.52")):
        check(f"wage {cell}", prints(m(cell), mean) and prints_root(rp.wage_variance(cell), error))
    check("wage exact", rp.wage_difference() == Fr(39475307, 14335860) and m("NJ change") - m("PA change") == Fr(11, 4))
    found = [(r, c, v, Fr(text)) for r, (line, printed) in enumerate(zip(rp.wage_table(), rp.WAGE_PRINTED), 1)
             for c, (v, text) in enumerate(zip(line, printed.split()), 1)]
    other = {(r, c): p for r, c, v, p in found if abs(v - p) > Fr(1, 200)}
    for r, c, v, p in found:
        check(f"wage table {r} {c}", (abs(v - p) <= Fr(1, 200)) != ((r, c) in {(2, 7), (2, 8), (3, 1), (3, 3), (4, 4)}))
    change = {g: m(f"{g} after") - m(f"{g} before") for g in ("PA", "NJ")}
    check("wage table: 2.76 is the difference of the rounded changes", prints(change["NJ"], "0.59") and prints(change["PA"], "-2.17")
          and Fr("0.59") - Fr("-2.17") == other[3, 3] == Fr("2.76"))
    check("wage table: differences of printed means", Fr("21.17") - Fr("23.33") == other[3, 1] and Fr("20.88") - Fr("20.21") == other[2, 7]
          and Fr("20.96") - Fr("20.21") == other[2, 8])
    differs("wage table: no such reason for 1.21", m("NJ low change"), "1.2048", "1.21")
    check("mandate corner sum", rp.corner_sum(rp.MANDATE) == Fr("-0.054"))
    faces = [rp.corner_sum({c[1:]: v for c, v in rp.MANDATE.items() if c[0] == g}) for g in rp.B]
    check("mandate faces", faces == [Fr("-0.008"), Fr("-0.062")] and faces[1] - faces[0] == Fr("-0.054"))


def thresholds() -> None:
    left, right = rp.house()
    check("house limits", prints(left["x0"], "0.454") and prints(right["x0"], "0.531") and rp.DATA["house"]["n"] == 6558)
    check("house jump", prints(rp.house_jump(), "0.077"))
    left, right = rp.house("previous")
    check("house, previous election", prints(right["x0"], "0.477") and prints(left["x0"], "0.481") and prints(rp.house_jump("previous"), "-0.0045"))
    check("house, previous election by degree", all(prints(rp.house_jump("previous", d), t)
                                                    for d, t in enumerate(("0.066", "-0.003", "0.033", "-0.0045", "-0.030", "0.005"), 1)))
    check("house, previous election: at least 0.03 in size with degrees one, three and five", all(abs(rp.house_jump("previous", d)) > Fr("0.03") for d in (1, 3, 5)))
    check("house, by degree", all(prints(rp.house_jump("next", d), t) for d, t in enumerate(("0.118", "0.052", "0.111", "0.077", "0.043", "0.067"), 1)))
    printed = {("all", 1): ("417.351", "0.030"), ("15", 1): ("363.635", "0.030"), ("10", 1): ("398.802", "0.038"), ("5", 1): ("197.997", "0.036"),
               ("all", 2): ("317.629", "0.029"), ("15", 2): ("311.837", "0.050"), ("all", 3): ("334.972", "0.041"), ("15", 3): ("407.556", "0.045")}
    whole = "whole ramp"
    for (width, degree), (grants, ratio) in printed.items():
        check(f"kink {width} {degree}, rate in whole percents", prints(100 * rp.kink("grants", width, degree, whole)[whole], grants)
              and prints(rp.kink_ratio(width, degree, whole), ratio))
        check(f"kink {width} {degree}, exact rate", prints(rp.kink_ratio(width, degree), ratio) == ((width, degree) in {("all", 1), ("10", 1), ("15", 1), ("all", 2)}))
    check("kink, ten points", prints(rp.kink_ratio("10", 1), "0.0376") and prints(rp.kink_ratio("10", 1, whole), "0.0375"))
    differs("kink of the grants, exact rate", 100 * rp.kink("grants", "10", 1)["ramp"], "405.6", "398.8")
    check("kink sample sizes", [rp.DATA["kink"][w]["n"] for w in ("all", "15", "10", "5")] == [2511, 2346, 2047, 1241])


def series() -> None:
    ratio, error, _ = rp.sicily_step()
    check("smoking ban", prints(ratio, "0.894"))
    low, high = (ratio * math.exp(s * 1.959963984540054 * error) for s in (-1, 1))
    check("smoking ban, upper limit", prints(high, "0.925"))
    differs("smoking ban, lower limit", low, "0.8647", "0.864")
    r = {y: rp.sicily_rate(y) for y in (2002, 2003, 2004, 2005)}
    check("smoking ban, three points", prints(r[2005] - (2 * r[2004] - r[2003]), "-26.5") and prints(r[2004] - 2 * r[2003] + r[2002], "-0.6"))
    level, jump, pulse = rp.nile_step()
    check("Nile step", jump == Fr(-68793, 284) and prints(jump, "-242.22887") and pulse == Fr(-28366, 71) and level == Fr("1097.75"))
    differs("Nile, 1913, fifth decimal", pulse, "-399.52113", "-399.52109")
    rest, *best = rp.nile_second_model()
    check("Nile, no drift once the step and 1913 are in", best == [0.0, 0.0])
    differs("Nile, noise variance with the step, divisor 100", rest / 100, "14400.6", "14124.7")
    differs("Nile, noise variance with the step, divisor 97", rest / 97, "14845.9", "14124.7")
    check("Nile, printed error of the step from the printed variance", prints_root(Fr("14124.7") * (Fr(1, 28) + Fr(1, 71)), "26.52"))
    seen, hidden = rp.nile_variances()
    check("Nile variances", prints(seen, "15098.5") and prints(hidden, "1469.18"))
    _, forecasts, gain = rp.nile_filter(seen, hidden)
    check("Nile gain", prints(gain, "0.267"))
    # the memory kernel K_r = W_xu W_uu^r W_ux with W_xx = W_ux = gain and W_xu = W_uu = 1 - gain, started from u_1 = first flow
    flow = [float(v) for _, v in rp.DATA["nile"]]
    past = flow[1:]
    kernel = [(1 - gain) * (1 - gain) ** r * gain for r in range(len(past) - 1)]
    memory = gain * past[-1] + sum(k * v for k, v in zip(kernel, reversed(past[:-1]))) + (1 - gain) ** len(past) * flow[0]
    check("Nile forecast from the kernel", abs(memory - forecasts[-1]) < 1e-9 and prints(forecasts[-1], "798.4"))
    check("Nile kernel", all(prints(k, t) for k, t in zip(kernel, ("0.196", "0.143", "0.105"))))


def histories() -> None:
    for value, text in zip(rp.plow(), ("-2.10", "-5.81", "-7.87")):
        check(f"plow {text}", prints(value, text))
    plug_in, sequential = rp.plow_plug_in()
    check("plow: sequential fits are the two-time formula", plug_in == sequential and prints(plug_in, "-8.64"))
    check("plow: Z ignored on the samples of the formula", [prints(v, t) for v, t in zip(rp.plow_without(), ("-8.38", "-7.59"))] == [True, True])
    check("plow sample sizes", [rp.DATA["plow"][k]["n"] for k in ("total", "income", "complete")] == [153, 144, 122])
    for years, seen, cut in ((3, "1.54", "1.23"), (5, "1.47", "1.16")):
        observed, after = rp.pain(years)
        check(f"pain {years}", prints(rp.odds_ratio(observed), seen) and prints(rp.odds_ratio(after), cut))
    cells = {(x, m, y): n for x, m, y, n in rp.DATA["pain"]["3"]}
    check("pain counts", sum(cells.values()) == 13887 and sum(n for (x, _, _), n in cells.items() if x) == 2169)
    check("pain, interviewed adults", rp.DATA["pain"]["interviewed"] == 13903)
    deaths = [sum(n for *_, y, n in rp.DATA["pain"][years] if y) for years in ("3", "5")]
    check("pain, deaths", deaths == [717, 1248])  # the article prints 718 and 1260
    opioid = [sum(n for (x, m, _), n in cells.items() if x == g and m) for g in rp.B]
    check("pain, opioids", opioid == [303, 382])


def others() -> None:
    # printed: the authors' posted output angev80.lst, Table 6, columns (1) and (2), and Table 7, column (2)
    check("family size, take-up", prints(rp.family("worked")[0], "0.059544"))
    for outcome, printed in (("worked", "-0.11730"), ("weeks", "-5.55877"), ("hours", "-4.54679")):
        taken, ratio = rp.family_adjusted(outcome)
        check(f"family size, {outcome}, with covariates", prints(taken, "0.061149") and prints(ratio, printed))
    ours = {k: (*rp.family(k)[1:], rp.family_adjusted(k)[1]) for k in rp.JOURNAL}
    gaps = [abs(Fr(t) / v - 1) for k, line in rp.JOURNAL.items() for t, v in zip(line, ours[k])] + [abs(Fr(rp.JOURNAL_TAKE_UP) / rp.family("worked")[0] - 1)]
    check("family size, distance from the journal's tables: up to 2.3 percent", len(gaps) == 10 and min(gaps) > 0 and prints(100 * max(gaps), "2.3"))
    held = rp.fit(rp.DATA["family"]["adjusted"], ["one", "same sex", *rp.MOTHER], "more than two children")
    listing = {"one": "0.363358", "age": "0.030206", "age at first birth": "-0.04513", "first a boy": "-0.00793", "second a boy": "-0.00869",
               "Black": "0.071419", "Hispanic": "0.156217", "other race": "0.072113"}
    check("family size, all other coefficients of the first fit", all(prints(held[k], t) for k, t in listing.items()))
    fall, taken, ratio = rp.supplement()
    check("supplement", prints(fall, "0.0026") and taken == Fr(9675, 12094) and ratio == Fr(10053, 3114275))
    differs("supplement, ratio", ratio, "0.0032", "0.0035")
    e = rp.framing
    check("framing", prints(e(0, 1) - e(0, 0), "0.10212") and prints(e(1, 1) - e(1, 0), "0.07066"))
    check("framing: total = direct + indirect", e(1, 1) - e(0, 0) == (e(1, 0) - e(0, 0)) + (e(1, 1) - e(1, 0)) == Fr(41, 394))
    check("framing: groups and error of the total", [sum(n for t, _, n, _ in rp.DATA["framing"]["cells"] if t == g) for g in rp.B] == [197, 68]
          and prints_root(rp.framing_variance(), "0.104") and rp.framing_variance() > ((e(1, 1) - e(0, 0)) / Fr("1.01")) ** 2)
    for name, text, printed in (("politics", "1.0406", "1.0555"), ("people", "2.9050", "2.9366"), ("performance", "0.4193", "0.4258")):
        ta, tb = rp.ratios(name)
        square = rp.sobel_square(name)
        check(f"Sobel {name}: found", prints_root(square, text) and ta * tb > 0)
        check(f"Sobel {name}: below print by 1.1 to 1.5 percent", (Fr("0.9845") * Fr(printed)) ** 2 < square < (Fr("0.9895") * Fr(printed)) ** 2)
        a, s, b, r = map(Fr, rp.PRINTED_PATHS[name])
        h = Fr(1, 20000)
        largest = 1 / (((s - h) / (a + h)) ** 2 + ((r - h) / (b + h)) ** 2)  # the square
        check(f"Sobel {name}: rounding of the inputs does not explain it", largest < (Fr(printed) - h) ** 2)
        check(f"Sobel {name}: printed ratios", all(prints(v, t) or abs(v / Fr(t) - 1) < Fr(3, 1000) for v, t in zip((ta, tb), rp.PRINTED_RATIOS[name])))
        check(f"Sobel {name} is below both ratios", square < min(ta**2, tb**2))

    def fits(divisor: int) -> bool:
        ranges = ((*rp.sobel_range(name, divisor), Fr(printed)) for name, printed in (("politics", "1.0555"), ("people", "2.9366"), ("performance", "0.4258")))
        return all(low <= (p + Fr(1, 20000)) ** 2 and (p - Fr(1, 20000)) ** 2 <= high for low, high, p in ranges)

    check("Sobel: a common divisor of the residual variances that gives all three printed values", [d for d in range(2, 1000) if fits(d)] == [140])
    first, second = rp.ratios("achievement values")
    check("Sobel, strong paths", prints_root(rp.sobel_square("achievement values"), "5.47") and first * second < 0)
    check("Sobel, labels of the figure", all(prints(abs(rp.sobel(n)), t) for n, t in zip(rp.PRINTED_PATHS, ("1.04", "2.91", "0.42", "5.47"))))
    studies = rp.markets()
    check("markets: 43 studies", len(studies) == 43)
    for m in studies:
        check(f"market study {m['study']}", prints(m["before"], m["printed"][0]) and prints(m["after"], m["printed"][1])
              and m["false share"] == 1 - m["after"] == cc.false_share(Fr(1, 20), m["power"], m["before"]))
    check("markets: mean false share", prints(sum((m["false share"] for m in studies), Fr(0)) / 43, "0.435"))


def quoted() -> None:
    """Every other value that the text or a figure quotes, to the digits shown there."""
    risks = [r for years in (3, 5) for r in rp.pain(years)]
    check("quoted: pain, exact", risks[1] == [Fr(69628216433, 1371402149124), Fr(26462305978, 428726430645)])
    for risk, texts, gap in zip(risks, (("4.8", "7.2"), ("5.1", "6.2"), ("8.4", "11.9"), ("8.8", "10.1")), ("2.4", "1.1", "3.5", "1.2")):
        check(f"quoted: pain {texts}", all(prints(100 * r, t) for r, t in zip(risk, texts)) and prints(100 * (risk[1] - risk[0]), gap))
    m = rp.wage_mean
    change = [m(f"{g} after") - m(f"{g} before") for g in ("NJ", "PA")]
    check("quoted: wage changes", change == [Fr(301064, 511995), Fr(-667, 308)] and prints(change[0], "0.5880") and prints(change[1], "-2.1656"))
    check("quoted: wage difference", prints(rp.wage_difference(), "2.7536"))
    table = rp.wage_table()
    for (row, column), text in {(2, 7): "0.6638", (2, 8): "0.7418", (4, 4): "1.2048", (3, 5): "0.8749", (3, 8): "2.9111", (4, 7): "3.3615"}.items():
        check(f"quoted: wage table {row} {column}", prints(table[row - 1][column - 1], text))
    shown = [[Fr(v) for v in line.split()] for line in rp.WAGE_PRINTED]
    check("quoted: three printed entries are 0.01 off the differences of printed numbers",
          [shown[1][4] - shown[0][4] - shown[2][4], shown[1][7] - shown[0][7] - shown[2][7], shown[3][3] - shown[3][5] - shown[3][6]] == [Fr("0.01")] * 3)
    left, right = rp.house()
    check("quoted: house", prints(right["x0"], "0.5308") and prints(left["x0"], "0.4542") and prints(rp.house_jump(), "0.0766"))
    gaps = [abs(rp.kink_ratio(w, d) - Fr(t)) for w, d, t in (("5", 1, "0.036"), ("15", 2, "0.050"), ("all", 3, "0.041"), ("15", 3, "0.045"))]
    check("quoted: kinks, the four that differ", all(Fr("0.0005") < g < Fr("0.0025") for g in gaps))
    for value, text in zip(rp.plow(), ("-2.103", "-5.806", "-7.869")):
        check(f"quoted: plow {text}", prints(value, text))
    e = rp.framing
    check("quoted: framing", e(0, 1) - e(0, 0) == Fr(17179423, 168226968) and e(1, 1) - e(1, 0) == Fr(6153, 87074))
    total = e(1, 1) - e(0, 0)
    check("quoted: framing shares", prints((e(0, 1) - e(0, 0)) / total, "0.98") and prints((e(1, 1) - e(1, 0)) / total, "0.68") and prints(total, "0.104"))
    taken, worked, ratio = rp.family("worked")
    check("quoted: family size", prints(-worked, "0.0079") and prints(ratio, "-0.1318") and prints(rp.family("weeks")[2], "-6.36")
          and prints(rp.family("hours")[2], "-5.19"))
    sizes = [rp.DATA["family"][g]["mothers"] for g in ("same sex", "different sex")]
    gram = rp.DATA["family"]["adjusted"]["gram"]
    check("quoted: family size, mothers", sum(sizes) == int(gram[0][0]) == 394840 and int(gram[1][1]) == sizes[0])
    check("quoted: smoking ban", prints(rp.sicily_step()[0], "0.8944"))


def in_court() -> None:
    """What the printed rates and risk ratios of studies used in court allow for one case; the judges of one court."""
    half = Fr(1, 2)
    seven = {who: rp.least_share(Fr(rp.COOK_DONE) / Fr(due)) for who, due in rp.COOK_DUE.items()}
    check("Cook: seven baselines", seven == {"Nathanson": Fr(60, 79), "Schonberger": Fr(57, 79), "Bear": Fr(55, 79), "Hugg": Fr(50, 79),
                                             "Nelson": Fr(48, 79), "Breman": Fr(42, 79), "Kurland": Fr(35, 79)})
    check("Cook: risk ratio and share as printed", prints(Fr(rp.COOK_DONE) / Fr(rp.COOK_DUE["Bear"]), "3.3") and prints(100 * seven["Bear"], "70"))
    check("Cook: six of seven", [who for who, share in seven.items() if share <= half] == ["Kurland"])
    check("Cook: not twice the upper limit", Fr(rp.COOK_DONE) < 2 * max(Fr(v) for v in rp.COOK_DUE.values()))
    check("Cook: the example in note 1", rp.least_share(Fr(100, 50)) == half and rp.least_share(Fr(4)) == Fr(3, 4))
    seen, expected = (Fr(v) for v in rp.MANKO)
    check("Manko", prints(seen / expected, "3.89") and rp.least_share(seen / expected) == Fr(21551, 29000))
    printed_ratio, factor, used = (Fr(v) for v in rp.MANKO_ADJUSTED)
    check("Manko: the ratio the judge used", prints(printed_ratio * factor, rp.MANKO_ADJUSTED[2]) and rp.least_share(used) == Fr(599, 849) > half)
    with_it, without = (Fr(v) for v in rp.MICHIGAN)
    check("Michigan: excess over six weeks", 6 * (with_it - without) == Fr("11.70"))
    check("Michigan", rp.least_share(with_it / without) == Fr(65, 77))
    years, people = rp.approve_ratios()
    (a, _, t), (b, _, u) = rp.APPROVE
    check("placebo trial: rates and ratio", prints(Fr(100 * a, t), "1.50") and prints(Fr(100 * b, u), "0.78") and prints(years, "1.92"))
    check("placebo trial: shares", (rp.least_share(years), rp.least_share(people)) == (Fr(1598, 3327), Fr(4382, 9959)))
    shares = {k: [rp.least_share(Fr(v)) for v in vs] for k, vs in rp.PRINTED_RISK_RATIOS.items()}
    printed = {"fallout": ("0.590", "0.153", "0.801"), "placebo": ("0.479", "0.160", "0.678"), "naproxen": ("0.580", "0.281", "0.750"),
               "heart attacks": ("0.800",), "asbestos": ("0.355",)}
    check("shares from printed ratios", shares.keys() == printed.keys() and all(
        len(shares[k]) == len(v) and all(prints(x, y) for x, y in zip(shares[k], v)) for k, v in printed.items()))
    check("Landrigan: as printed", prints(100 * shares["asbestos"][0], "35"))
    check("Allen: the expert's 59 percent", prints(100 * shares["fallout"][0], "59"))
    check("the upper end is 1 for rates this small", all(lg.necessity_range(p1, p0)[1] == 1 for p1, p0 in (
        (with_it / 10**6, without / 10**6), (Fr(a, 1287), Fr(b, 1299)), (Fr(rp.COOK_DONE) / 10**6, Fr("0.44") / 10**6))))
    study, theirs = rp.WEEKS_STUDY, {w: rp.least_share(Fr(r)) for w, r in rp.WEEKS_PLAINTIFF.items()}
    check("weeks: the study's author", [w for w, (lo, _) in study.items() if Fr(lo) > 50] == list(range(1, 9))
          and all(Fr(hi) < 50 for w, (_, hi) in study.items() if w > 8) and sorted(study) == list(range(1, 13)))
    check("weeks: the plaintiff's expert", all(share > half for share in theirs.values())
          and [w for a, b in rp.WEEKS_PLAINTIFF for w in range(a, b + 1)] == list(range(1, 17)))
    check("weeks: shares from the printed ratios", [f"{100 * float(v):.1f}" for v in theirs.values()] ==
          ["78.3", "92.0", "93.9", "85.3", "80.5", "69.2", "67.5", "69.1"])
    check("weeks: without the challenged cases", prints(100 * rp.least_share(Fr(rp.WEEKS_CHALLENGED)), "61.7"))
    (fast, slow), seen_at = rp.PERKINS_SPEEDS, rp.PERKINS_SEEN
    check("train: stopping from the lower speed", rp.stopping(rp.PERKINS_STOP, fast, slow) == Fr(781250, 1369)
          and prints(rp.stopping(rp.PERKINS_STOP, fast, slow), "571") and min(rp.stopping(rp.PERKINS_STOP, fast, v) for v in (fast, slow)) > max(seen_at))
    late = [(rp.seconds(d, fast), rp.seconds(d, slow)) for d in seen_at]
    check("train: time to the crossing", [(f"{float(a):.2f}", f"{float(b):.2f}") for a, b in late] == [("1.11", "1.64"), ("0.74", "1.09"), ("0.55", "0.82")])
    check("train: what the lower speed gains", [f"{float(b - a):.2f}" for a, b in late] == ["0.53", "0.35", "0.27"])
    answers = rp.JUDGES
    check("judges: ten each", all(len(v) == 10 for v in answers.values()) and [sum(a is None for a in v) for v in answers.values()] == [0, 2, 2, 1])
    doubt = [Fr(a[0]) for a in answers["beyond a reasonable doubt"] if a]
    check("judges: reasonable doubt", [min(doubt), max(doubt), sorted(doubt)[4]] == [76, 95, 85])
    firm = [Fr(end) for a in answers["clear and convincing"] if a for end in a]
    check("judges: clear and convincing", [min(firm), max(firm)] == [60, 75])
    check("judges: preponderance", {a[0] for a in answers["preponderance"] if a} == {"50", "50.1", "51"})
    # a claim of five elements, each proved to the lowest and to the highest of the ten figures for reasonable doubt
    check("judges: five elements", [lg.claim_range([v / 100] * 5)[0] for v in (min(doubt), max(doubt))] == [0, Fr(3, 4)])


def drawn() -> None:
    """The inputs of the figures that no other check pins."""
    seen, hidden = rp.nile_variances()
    forecasts, flow = rp.nile_filter(seen, hidden)[1], [float(v) for _, v in rp.DATA["nile"]]
    guess, spread, good = flow[0], seen + hidden, len(forecasts) == 101
    for year in range(1, 100):  # each forecast uses earlier flows only
        good = good and abs(forecasts[year] - guess) < 1e-9
        weight = spread / (spread + seen)
        guess, spread = guess + weight * (flow[year] - guess), spread * (1 - weight) + hidden
    check("drawn: Nile forecasts", good and [y for y, _ in rp.DATA["nile"]] == [str(y) for y in range(1871, 1971)])
    ten = rp.DATA["kink"]["10"]
    at, years = ten["names"].index, [n for n in ten["names"] if n.startswith("year")]
    whole = [sum(Fr(ten["gram"][max(at(name), at(y))][min(at(name), at(y))]) for y in years) for name in ("grants", "admin")]
    bins = rp.DATA["kink"]["bins"]
    check("drawn: the Swedish averages add up to the fitted sample", [b[0] for b in bins] == list(range(-10, 10))
          and sum(b[1] for b in bins) == ten["n"] and [sum(Fr(b[k]) for b in bins) for k in (2, 3)] == whole)
    check("drawn: Sicily, month, time and ban", all((int(r[0]) - 2002) * 12 + int(r[1]) == int(r[3]) == i and int(r[4]) == int(i > 36)
                                                    for i, r in enumerate(rp.DATA["sicily"], 1)) and len(rp.DATA["sicily"]) == 59)
    line = rp.sicily_step()[2]
    check("drawn: Sicily, line", prints(math.exp(line[1]), "0.8944") and 0 < line[2] < 0.01)
    check("drawn: House, positions and size of the averages", [b[0] for b in rp.DATA["house"]["bins"]] == list(range(-25, 25))
          and all(0 < Fr(b[2]) / b[1] < 1 for b in rp.DATA["house"]["bins"]))
    results = [m["replicated"] for m in rp.markets()]
    check("drawn: markets, outcomes", [results.count("Yes"), results.count("No"), len(results)] == [15, 25, 43])
    means = {(g, s, t): v for g, row in ((1, "1.547 1.513 1.369 1.397"), (0, "1.759 1.748 1.630 1.627"))
             for (s, t), v in zip(((1, 0), (1, 1), (0, 0), (0, 1)), row.split())}
    check("drawn: mandate, a second copy of the eight means", means == rp.MANDATE)


def units() -> None:
    """The results that carry units, recomputed with the units attached."""
    u: Any = pint.UnitRegistry()
    for line in ("krona = [money]", "person = [people]", "post = [posts]", "admission = [admissions]"):
        u.define(line)
    # staff is stored in posts per thousand people, grants in hundreds of kronor per person, both kinks per percentage point
    staff = float(rp.kink("admin", "10", 1)["ramp"]) * u.post / (1000 * u.person)
    grants = 100 * float(rp.kink("grants", "10", 1)["ramp"]) * u.krona / u.person
    ratio = staff / grants / (u.post / (1e5 * u.krona))  # posts per 100,000 kronor: thousand people times 100 kronor each
    check("units, ratio of kinks", bool(ratio.dimensionless) and prints(ratio.to("").magnitude, "0.0376"))
    rows = [r for r in rp.DATA["sicily"] if r[0] == "2005"]
    rate = sum(float(r[2]) for r in rows) * u.admission / (sum(float(r[5]) for r in rows) * u.person * u.year)
    rate = rate / (u.admission / (1e5 * u.person * u.year))
    check("units, admissions", bool(rate.dimensionless) and abs(rate.to("").magnitude - float(rp.sicily_rate(2005))) < 1e-9)
    flow = 1e8 * u.meter**3
    noise, drift = 15098.5 * flow**2, 1469.18 * flow**2
    spread = (drift + (drift**2 + 4 * drift * noise) ** 0.5) / 2  # steady state: spread^2 = drift (spread + noise)
    gain = spread / (spread + noise)
    check("units, Nile", bool(gain.dimensionless) and prints(gain.to("").magnitude, "0.267"))


arithmetic()
tracing()
climbing()
differences()
thresholds()
series()
histories()
others()
quoted()
in_court()
drawn()
units()
print(f"PASS={passed} FAIL={failed}")
raise SystemExit(failed > 0)
