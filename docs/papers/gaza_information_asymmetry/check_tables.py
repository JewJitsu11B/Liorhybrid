"""Checks that the generated tables and inline numbers of the quantitative pilot are current and consistent.

1. Up to date.  quant/make_tables.py is run in memory and every file it would write is compared,
   byte for byte, with the file on disk (quant/tables/quant_numbers.tex, quant_tables.tex, *.csv).
2. Keys.  Every quantity the paper prints with \\q{key} is defined; every generated table body the
   paper uses is defined; the paper inputs the two generated files.
3. No stray figures.  Every passage of the paper that reports the pilot sits between the markers
   %<quant-section> and %</quant-section> (abstract, Section 7, limitations, Appendix D). Inside
   them a decimal number in running text must come from \\q{...} or from the short list of
   constants below (thresholds).
4. Independent recomputation in exact rational arithmetic, from quant/results/gold_cells.json alone,
   of every design-weighted estimate and of the coded counts printed in the prevalence table.
5. Rounding.  The printed text of each probability lies within half a unit of its last place of the
   stored value, and is an endpoint (0 or 1) only when the stored value is.
6. Claims made in words.  Each comparison, ordering or count that the paper states in prose about
   the pilot ("falls below", "each of them", "highest in", "no draw was tied") is recomputed from
   the results files.

Prints PASS/FAIL counts.
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "quant"))

import make_tables as mt

PASS = 0
FAIL = 0


def check(name: str, ok: bool) -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {name}")


# 1. up to date ---------------------------------------------------------------------------------
files = mt.build()
for path, text in files.items():
    check(f"{path.relative_to(HERE)} is current", path.exists() and path.read_text(encoding="utf-8") == text)
check("thirteen files are generated", len(files) == 13)

# 2. keys ---------------------------------------------------------------------------------------
numbers = files[HERE / "quant" / "tables" / "quant_numbers.tex"]
defined = set(re.findall(r"\\csname q@([^\\]+)\\endcsname\{", numbers))
paper = (HERE / "paper.tex").read_text(encoding="utf-8")
used = re.findall(r"\\q\{([^{}]+)\}", paper)
check("the paper prints at least one generated quantity", len(used) > 0)
for key in sorted(set(used)):
    check(f"\\q{{{key}}} is defined", key in defined)
tables = files[HERE / "quant" / "tables" / "quant_tables.tex"]
bodies = set(re.findall(r"\\newcommand\{\\(quant[a-z]+)\}", tables))
for body in sorted(set(re.findall(r"\\(quant[a-z]+rows)\b", paper))):
    check(f"table body \\{body} is defined", body in bodies)
check("the paper inputs quant/tables/quant_numbers.tex", "\\input{quant/tables/quant_numbers}" in paper)
check("the paper inputs quant/tables/quant_tables.tex", "\\input{quant/tables/quant_tables}" in paper)

# 3. no stray decimals where the pilot is reported -------------------------------------------------
# 0.622 is 2*JS(0,1/2) rounded down, a constant of the divergence, not a data value
ALLOWED = {"0.05", "0.95", "0.975", "0.8", "0.7", "0.5", "0.622"}
regions = re.findall(r"%<quant-section>(.*?)%</quant-section>", paper, flags=re.S)
check("the pilot is reported in marked passages", len(regions) >= 1)
check("markers are balanced", paper.count("%<quant-section>") == paper.count("%</quant-section>") == len(regions))
outside = re.sub(r"%<quant-section>.*?%</quant-section>", "", paper, flags=re.S)
check("no generated quantity is printed outside the marked passages", "\\q{" not in outside)
for i, region in enumerate(regions, 1):
    body_text = re.sub(r"\\q\{[^{}]+\}", "", region)
    body_text = re.sub(r"(?m)(?<!\\)%.*$", "", body_text)
    body_text = re.sub(r"\\(?:includegraphics|label|ref|cite|input)(?:\[[^\]]*\])?\{[^{}]*\}", "", body_text)
    stray = sorted({d for d in re.findall(r"(?<![\w.])\d*\.\d+(?![\w.])", body_text) if d not in ALLOWED})
    check(f"no hand-typed decimals in marked passage {i} (found {stray})", not stray)

# 4. independent recomputation --------------------------------------------------------------------
cells: dict[str, Any] = json.loads((HERE / "quant" / "results" / "gold_cells.json").read_text(encoding="utf-8"))
rows = list(csv.DictReader(io.StringIO(files[HERE / "quant" / "tables" / "prevalence.csv"])))
by = {(r["stratum"], r["code"]): r for r in rows}
for stratum, cs in cells["strata"].items():
    total = sum(int(c["N"]) for c in cs)
    n = sum(int(c["n"]) for c in cs)
    for theme in cells["themes"]:
        dw = sum((Fraction(int(c["N"]) * int(c["positives"][theme]), int(c["n"])) for c in cs), Fraction(0)) / total
        x = sum(int(c["positives"][theme]) for c in cs)
        r = by[(stratum, theme)]
        check(f"{stratum} {theme}: design-weighted estimate", abs(Fraction(r["design_weighted"]) - dw) <= Fraction(1, 10**5))
        check(f"{stratum} {theme}: coded positives and n", int(r["coded_positives"]) == x and int(r["n_coded"]) == n)
        check(f"{stratum} {theme}: interval contains the posterior mean",
              float(r["ci95_low"]) <= float(r["posterior_mean"]) <= float(r["ci95_high"]))
    for stance in ("pal", "isr", "both", "neither"):
        dw = sum((Fraction(int(c["N"]) * int(c["stance"][stance]), int(c["n"])) for c in cs), Fraction(0)) / total
        r = by[(stratum, f"stance={stance}")]
        check(f"{stratum} stance {stance}: design-weighted share", abs(Fraction(r["design_weighted"]) - dw) <= Fraction(1, 10**5))
frames = list(csv.DictReader(io.StringIO(files[HERE / "quant" / "tables" / "frames.csv"])))
for fr in frames:
    removed = sum(int(fr[f"removed_IC{i}"]) for i in range(1, 6))
    check(f"{fr['stratum']}: raw = kept + removed", int(fr["raw"]) == int(fr["kept"]) + removed)
    check(f"{fr['stratum']}: cells sum to the frame", int(fr["ordinary_cell_N"]) + int(fr["flagged_cell_N"]) == int(fr["kept"]))
    check(f"{fr['stratum']}: coded posts sum over cells", int(fr["ordinary_cell_n"]) + int(fr["flagged_cell_n"]) == int(fr["n_coded"]))
check("six strata", len(frames) == 6)
contrasts = list(csv.DictReader(io.StringIO(files[HERE / "quant" / "tables" / "contrasts.csv"])))
check("180 one-sided contrasts", len(contrasts) == 180)
levels = {"95": Fraction(19, 20), "975": Fraction(39, 40), "79": Fraction(79, 80), "119": Fraction(119, 120),
          "239": Fraction(239, 240), "3599": Fraction(3599, 3600)}
value = dict(re.findall(r"\\csname q@([^\\]+)\\endcsname\{(.*)\}", numbers))
for name, lev in levels.items():
    count = sum(1 for r in contrasts if Fraction(r["p_jeffreys"]) > lev)
    check(f"count of contrasts above {lev}", value[f"con:above:{name}"] == str(count))
    stays = 0
    for r in contrasts:
        readings = [r[k] for k in ("p_jeffreys", "p_uniform_prior", "p_process_low", "p_process_high", "p_one_positive_fewer_in_a",
                                   "p_one_positive_more_in_b", "p_jeffreys_second_round_codes", "p_uniform_second_round_codes")]
        if all(Fraction(v) > lev for v in readings if v != ""):
            stays += 1
    check(f"count of contrasts above {lev} under every reading", value[f"con:robust:{name}"] == str(stays))
for a in ("P1|scrape", "P2|media", "P2|open:gramgrin", "P2|scrape", "P3|open:wdj1995", "P3|scrape"):
    for b in ("P1|scrape", "P2|media", "P2|open:gramgrin", "P2|scrape", "P3|open:wdj1995", "P3|scrape"):
        if a < b:
            for theme in cells["themes"]:
                fwd = next(r for r in contrasts if (r["a"], r["b"], r["theme"]) == (a, b, theme))
                rev = next(r for r in contrasts if (r["a"], r["b"], r["theme"]) == (b, a, theme))
                check(f"{a} / {b} {theme}: the two directions are mirror images",
                      abs(float(fwd["diff_mean"]) + float(rev["diff_mean"])) < 2e-5
                      and float(fwd["p_jeffreys"]) + float(rev["p_jeffreys"]) <= 1 + 2e-6)

# 5. rounding ---------------------------------------------------------------------------------------
for r in contrasts:
    code = f"{mt.CODE[r['a']]}-{mt.CODE[r['b']]}:{r['theme']}"
    for field, places in (("pJ", 3), ("pJ4", 4), ("pU", 3), ("pU4", 4), ("pR", 3), ("pR4", 4)):
        column = {"pJ": "p_jeffreys", "pU": "p_uniform_prior", "pR": "p_jeffreys_second_round_codes"}[field.rstrip("4")]
        stored, shown = Fraction(r[column]), value[f"con:{code}:{field}"]
        digits = len(shown.split(".")[1])
        ok = abs(Fraction(shown) - stored) <= Fraction(1, 2 * 10**digits) and digits >= places
        ok = ok and ((Fraction(shown) in (0, 1)) == (stored in (0, 1)))
        check(f"rounding of con:{code}:{field}", ok)

# 6. claims made in words -----------------------------------------------------------------------------
RESULTS = HERE / "quant" / "results"
pdoc: dict[str, Any] = json.loads((RESULTS / "posterior.json").read_text(encoding="utf-8"))
cov: dict[str, Any] = json.loads((RESULTS / "coverage_posterior.json").read_text(encoding="utf-8"))
frames_json: dict[str, Any] = json.loads((RESULTS / "frames.json").read_text(encoding="utf-8"))
GAZA, RI, RP, MEDIA, RIGHT, WEST = "P1|scrape", "P2|scrape", "P3|scrape", "P2|media", "P2|open:gramgrin", "P3|open:wdj1995"
P95 = Fraction(19, 20)


def con(a: str, b: str, theme: str) -> dict[str, str]:
    return next(r for r in contrasts if (r["a"], r["b"], r["theme"]) == (a, b, theme))


def prev(stratum: str, theme: str) -> dict[str, str]:
    return by[(stratum, theme)]


# Section 7, result (i): the T4 contrast within Reddit
t4 = con(RP, RI, "T4")
check("T4 r/Palestine - r/Israel: above 0.95 under the Jeffreys and uniform priors, the process bound, "
      "one positive fewer and the second-round codes",
      all(Fraction(t4[k]) > P95 for k in ("p_jeffreys", "p_uniform_prior", "p_process_low", "p_one_positive_fewer_in_a",
                                           "p_jeffreys_second_round_codes", "p_uniform_second_round_codes")))
check("T4 r/Palestine - r/Israel: below 0.95 with one more positive in r/Israel", Fraction(t4["p_one_positive_more_in_b"]) < P95)
check("T4 r/Palestine - r/Israel: Fisher's one-sided p is above 0.05", Fraction(t4["fisher_one_sided_p"]) > Fraction(1, 20))
check("T4 r/Palestine - r/Israel: the difference is positive", float(t4["diff_mean"]) > 0)

# result (ii): the Israeli media channels
high = [r for r in contrasts if Fraction(r["p_jeffreys"]) > Fraction(119, 120)]
check("every contrast above 119/120 sets another frame above the media channels on T1 or T2",
      len(high) > 0 and all(r["b"] == MEDIA and r["theme"] in ("T1", "T2") for r in high))
kind = {RI: "comments", RP: "comments", WEST: "comments", RIGHT: "partisan", GAZA: "news"}
for name in ("comments", "partisan", "news"):
    check(f"contrasts above 119/120 with a frame of kind '{name}' first",
          value[f"con:media:119:{name}"] == str(sum(1 for r in high if kind[r["a"]] == name)))
check("the kinds account for every contrast above 119/120",
      sum(int(value[f"con:media:119:{name}"]) for name in ("comments", "partisan", "news")) == len(high) == int(value["con:above:119"]))
check("the one news-channel contrast above 119/120 is the Gaza-side channel on T1",
      [(r["a"], r["theme"]) for r in high if kind[r["a"]] == "news"] == [(GAZA, "T1")])
check("the media channels carry almost none of the themes: posterior means at most 0.05, at most one coded positive each",
      all(float(prev(MEDIA, t)["posterior_mean"]) <= 0.05 and int(prev(MEDIA, t)["coded_positives"]) <= 1 for t in cells["themes"]))
check("the two kinds of news channel share platform window and script",
      (frames_json[GAZA]["first_day"], frames_json[GAZA]["last_day"]) == (frames_json[MEDIA]["first_day"], frames_json[MEDIA]["last_day"])
      and set(frames_json[GAZA]["script"]) == set(frames_json[MEDIA]["script"]) == {"latin"})
check("Gaza-side channel against media: T2 is less clear than T1",
      Fraction(con(GAZA, MEDIA, "T2")["p_jeffreys"]) < Fraction(con(GAZA, MEDIA, "T1")["p_jeffreys"])
      and Fraction(con(GAZA, MEDIA, "T2")["p_jeffreys"]) < Fraction(119, 120))

# result (iii): T3 and T4 in right-wing Israeli Telegram
others = [k for k in (GAZA, RI, RP, MEDIA, WEST)]
check("T3 is highest in right-wing Israeli Telegram (posterior mean and design-weighted estimate)",
      all(float(prev(RIGHT, "T3")["posterior_mean"]) > float(prev(k, "T3")["posterior_mean"])
          and float(prev(RIGHT, "T3")["design_weighted"]) > float(prev(k, "T3")["design_weighted"]) for k in others))
check("T4 in right-wing Israeli Telegram: its interval overlaps r/Palestine's",
      float(prev(RIGHT, "T4")["ci95_high"]) >= float(prev(RP, "T4")["ci95_low"])
      and float(prev(RP, "T4")["ci95_high"]) >= float(prev(RIGHT, "T4")["ci95_low"]))

# result (iv): divergence and the odd one out
check("every projection interval for D reaches 0", all(float(p_["D_projection_interval"][0]) == 0.0 for p_ in pdoc["pairs"].values()))
vote = pdoc["triples"][" / ".join((GAZA, RI, RP))]
null = next(r for r in cov["runs"] if r["scenario"] == "equal strata" and r["design"].startswith("pilot"))["odd_one_out"]
check("odd one out: r/Palestine, then the Gaza-side channel, then r/Israel", vote[RP] > vote[GAZA] > vote[RI])
check("odd one out: the observed largest vote lies between the median and the upper quartile for equal frames",
      float(null["largest_vote_quantiles"]["q50"]) < float(vote[RP]) < float(null["largest_vote_quantiles"]["q75"]))
check("odd one out: no draw was tied", value["odd:ties"] == "0")

# "What the pilot does not show" and Appendix D
check("no contrast clears 3599/3600 under every reading", value["con:robust:3599"] == "0")
check("the ordinary cell holds most of every frame", all(int(fr["ordinary_cell_N"]) > int(fr["flagged_cell_N"]) for fr in frames))
check("one code in an ordinary cell moves a share by two to three and a half points",
      all(Fraction(2, 100) <= Fraction(int(fr["ordinary_cell_N"]), int(fr["kept"]) * int(fr["ordinary_cell_n"])) <= Fraction(35, 1000)
          for fr in frames))
check("Kish effective sizes lie between 30 and the number coded",
      all(30 <= float(fr["n_eff_kish"]) <= int(fr["n_coded"]) for fr in frames))
zero_run = next(r for r in cov["runs"] if r["scenario"] == "boundary themes" and r["design"].startswith("pilot"))
worst = min(zero_run["interval_coverage"], key=lambda t: float(zero_run["interval_coverage"][t]))
j = cov["themes"].index(worst)
check("the lowest interval coverage belongs to a theme confined to the flagged cell",
      float(cov["profiles"]["zero"][0][j]) == 0.0 and float(cov["profiles"]["zero"][1][j]) > 0.0)
t4_run = next(r for r in cov["runs"] if r["scenario"] == "T4 higher in the second stratum" and r["design"].startswith("pilot"))
check("pilot design: power for the T4 gap at 0.95 is below 0.8",
      float(t4_run["rule_rate_second_above_first"]["jeffreys"]["0.95"]["per_theme"]["T4"]) < 0.8)
check("coverage study: pilot design codes 30 + 30 and the planned design 270 + 30",
      {r["design"] for r in cov["runs"]} == {"pilot (30 + 30 per stratum)", "planned (270 + 30 per stratum)"})
check("classifier validation covers five frames of six themes", value["clf:strata"] == "5" and len(cells["themes"]) == 6)
check("the frame added later is the only one outside the classifier validation",
      int(value["n:round1"]) + int(value["n:med"]) == int(value["n:all"]))

print(f"PASS={PASS} FAIL={FAIL}")
sys.exit(1 if FAIL else 0)
