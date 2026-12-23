#!/usr/bin/env python3
"""Tables and inline numbers of the quantitative pilot, generated from quant/results/*.json.

No number of the pilot is typed by hand in the paper (abstract, Section 7, limitations, Appendix D).
This module reads the committed aggregate results and writes

  quant/tables/quant_numbers.tex   one TeX definition per reported quantity; the paper prints a
                                   quantity with \\q{key}, and an undefined key stops the build
  quant/tables/quant_tables.tex    the bodies of the LaTeX tables
  quant/tables/*.csv               the same figures as flat tables for reuse

The two TeX files are fragments read by \\input. They live beside the CSV files, not in the paper
directory, because the battery compiles every .tex file it finds there as a document.

Run from anywhere:  python3 -I quant/make_tables.py          (writes the files)
                    python3 -I quant/make_tables.py --check  (exit 1 if a file on disk is stale)

`check_tables.py` in the paper directory runs the comparison as part of the battery.

Rounding. Shares are printed to two decimals and probabilities to three, by round-half-even on the
value stored in the results file (itself rounded to five or six decimals). A probability is never
printed as 1.000 or 0.000 unless it is exactly 1 or 0: values that would round to an endpoint are
printed to as many decimals as it takes to show a digit that differs from the endpoint (0.99987 is
printed as 0.9999). Keys ending in `4` carry four decimals for comparison with a threshold.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
PAPER = HERE.parent
OUT_CSV = HERE / "tables"

THEMES = ("T1", "T2", "T3", "T4", "T5", "T6")
# key, code used in \q keys, name in running text, name in table rows, source description
STRATA: tuple[tuple[str, str, str, str, str], ...] = (
    ("P1|scrape", "ch", "the Gaza-side channel", "Gaza-side news channel", "Telegram channel of a Palestinian news network"),
    ("P2|scrape", "rI", "r/Israel", "r/Israel", "Reddit comments containing ``Gaza''"),
    ("P3|scrape", "rP", "r/Palestine", "r/Palestine", "Reddit comments containing ``Gaza''"),
    ("P2|media", "med", "the Israeli media channels", "Israeli media channels", "two English-language Telegram channels of Israeli news outlets"),
    ("P2|open:gramgrin", "rw", "right-wing Israeli Telegram", "Israeli right-wing Telegram", r"open corpus~\cite{gramgrin}"),
    ("P3|open:wdj1995", "x", "the Western X replies", "Western X replies", r"open corpus~\cite{wdj1995}"),
)
CODE = {k: c for k, c, _t, _r, _s in STRATA}
ROW = {k: r for k, _c, _t, r, _s in STRATA}
SOURCE = {k: s for k, _c, _t, _r, s in STRATA}
PLATFORM = {"P1|scrape": "Telegram", "P2|scrape": "Reddit", "P3|scrape": "Reddit", "P2|media": "Telegram",
            "P2|open:gramgrin": "Telegram", "P3|open:wdj1995": "X"}
ATTRITION = {  # stratum -> frames in attrition.json
    "P1|scrape": ("P1__tg_qudsnen",), "P2|scrape": ("P2__reddit_israel_comments",),
    "P3|scrape": ("P3__reddit_palestine_comments",), "P2|media": ("P2__tg_iltv_en", "P2__tg_jpost_en"),
    "P2|open:gramgrin": ("P2__hf_gramgrin_telegram",), "P3|open:wdj1995": ("P3__hf_wdj1995_western",),
}
MAIN_TRIPLE = ("P1|scrape", "P2|scrape", "P3|scrape")
LEVELS: tuple[tuple[str, Fraction], ...] = (
    ("95", Fraction(19, 20)), ("975", Fraction(39, 40)), ("79", Fraction(79, 80)),
    ("119", Fraction(119, 120)), ("239", Fraction(239, 240)), ("3599", Fraction(3599, 3600)),
)
MONTHS = ("Jan.", "Feb.", "Mar.", "Apr.", "May", "June", "July", "Aug.", "Sep.", "Oct.", "Nov.", "Dec.")


def read(name: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((RES / name).read_text(encoding="utf-8"))
    return out


def dec(x: float, places: int) -> str:
    """Round-half-even to `places` decimals, as text."""
    return f"{x:.{places}f}"


def share(x: float) -> str:
    return dec(x, 2)


def share_tab(x: float) -> str:
    """Two decimals without the leading zero, for dense tables."""
    s = dec(x, 2)
    return s[1:] if s.startswith("0.") else s


def prob(x: float, places: int = 3) -> str:
    """A probability, never printed as an endpoint it does not equal."""
    if x in (0.0, 1.0):
        return dec(x, places)
    p = places
    while p < 8 and float(dec(x, p)) in (0.0, 1.0):
        p += 1
    return dec(x, p)


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def day(iso: str) -> str:
    y, m, d = iso.split("-")
    return f"{int(d)}~{MONTHS[int(m) - 1]}~{y}"


def month(iso: str) -> str:
    y, m, _d = iso.split("-")
    return f"{MONTHS[int(m) - 1]}~{y}"


class Numbers:
    """The key -> text map behind \\q{key}."""

    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def put(self, key: str, text: str) -> None:
        if key in self.items:
            raise KeyError(f"duplicate key {key}")
        self.items[key] = text

    def tex(self) -> str:
        lines = ["% Generated by quant/make_tables.py from quant/results/*.json. Do not edit.",
                 r"\makeatletter",
                 r"\newcommand{\q}[1]{\ifcsname q@#1\endcsname\csname q@#1\endcsname\else"
                 r"\errmessage{quant_numbers.tex: undefined quantity #1}\fi}"]
        lines += [rf"\expandafter\def\csname q@{k}\endcsname{{{v}}}" for k, v in sorted(self.items.items())]
        lines.append(r"\makeatother")
        return "\n".join(lines) + "\n"


def csv_text(header: list[str], rows: list[list[Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def pair_key(a: str, b: str) -> str:
    return f"{CODE[a]}-{CODE[b]}"


def build() -> dict[Path, str]:
    post, post2 = read("posterior.json"), read("posterior_recoded.json")
    frames, attr = read("frames.json"), read("attrition.json")
    agree, agree2, stab = read("intercoder_agreement.json"), read("intercoder_agreement_round2.json"), read("recode_stability.json")
    cov, clf = read("coverage_posterior.json"), read("classifier_rg_inadmissible.json")
    num = Numbers()
    files: dict[Path, str] = {}
    keys = [k for k, *_ in STRATA]
    assert set(keys) == set(post["strata"]), "strata in posterior.json differ from the table order"

    # ---- frames ------------------------------------------------------------------------------
    frame_rows: list[list[Any]] = []
    tab_frames: list[str] = []
    tot_raw = tot_kept = tot_coded = 0
    for k in keys:
        st, fr = post["strata"][k], frames[k]
        raw = sum(int(attr[a]["raw"]) for a in ATTRITION[k])
        kept = sum(int(attr[a]["kept"]) for a in ATTRITION[k])
        assert kept == int(fr["posts"]) == int(st["frame_size"]), k
        removed = {ic: sum(int(attr[a][ic]) for a in ATTRITION[k]) for ic in ("IC1", "IC2", "IC3", "IC4", "IC5")}
        fcells: list[dict[str, Any]] = st["cells"]
        ordinary = next(c for c in fcells if int(c["rare"]) == 0)
        flagged = next((c for c in fcells if int(c["rare"]) == 1), None)
        fN, fn = (int(flagged["N"]), int(flagged["n"])) if flagged is not None else (0, 0)
        c = CODE[k]
        num.put(f"frame:{c}:raw", thousands(raw))
        num.put(f"frame:{c}:kept", thousands(kept))
        num.put(f"frame:{c}:clusters", thousands(int(fr["clusters"])))
        num.put(f"frame:{c}:first", day(fr["first_day"]))
        num.put(f"frame:{c}:last", day(fr["last_day"]))
        num.put(f"n:{c}", str(int(st["n_coded"])))
        num.put(f"neff:{c}", dec(float(st["n_eff_kish"]), 1))
        num.put(f"cell:{c}:N0", thousands(int(ordinary["N"])))
        num.put(f"cell:{c}:n0", str(int(ordinary["n"])))
        num.put(f"cell:{c}:N1", thousands(fN))
        num.put(f"cell:{c}:n1", str(fn))
        tot_raw, tot_kept, tot_coded = tot_raw + raw, tot_kept + kept, tot_coded + int(st["n_coded"])
        frame_rows.append([k, ROW[k], PLATFORM[k], raw, kept, *removed.values(), int(fr["clusters"]), fr["first_day"],
                           fr["last_day"], int(ordinary["N"]), int(ordinary["n"]), fN, fn, int(st["n_coded"]),
                           st["n_eff_kish"]])
        period = f"{month(fr['first_day'])}--{month(fr['last_day'])}" if fr["first_day"][:7] != fr["last_day"][:7] else month(fr["first_day"])
        tab_frames.append(f"{ROW[k]} & {SOURCE[k]} & {thousands(raw)} & {thousands(kept)} & {thousands(int(fr['clusters']))} & "
                          f"{period} & {int(ordinary['n'])}\\,+\\,{fn}\\\\")
    num.put("frame:all:raw", thousands(tot_raw))
    num.put("frame:all:kept", thousands(tot_kept))
    num.put("n:all", str(tot_coded))
    coded = [int(post["strata"][k]["n_coded"]) for k in keys]
    neff = [float(post["strata"][k]["n_eff_kish"]) for k in keys]
    num.put("n:min", str(min(coded)))
    num.put("n:max", str(max(coded)))
    num.put("neff:min", dec(min(neff), 1))
    num.put("neff:max", dec(max(neff), 1))
    num.put("n:round1", str(tot_coded - int(post["strata"]["P2|media"]["n_coded"])))
    for script in ("hebrew", "latin", "arabic"):
        num.put(f"frame:rw:{script}", thousands(int(frames["P2|open:gramgrin"]["script"][script])))
    assert all(set(frames[k]["script"]) == {"latin"} for k in keys if k != "P2|open:gramgrin"), "a frame is not all Latin-script"
    for rule in ("IC1", "IC2", "IC3", "IC4", "IC5"):
        num.put(f"ic:{rule}", thousands(sum(int(a[rule]) for a in attr.values())))
    num.put("ic:IC5:rI", thousands(int(attr["P2__reddit_israel_comments"]["IC5"])))
    num.put("ic:IC5:rP", thousands(int(attr["P3__reddit_palestine_comments"]["IC5"])))
    assert all(int(next(c for c in post["strata"][k]["cells"] if int(c["rare"]) == 0)["N"]) * 2 > int(post["strata"][k]["frame_size"])
               for k in keys), "an ordinary cell holds less than half of its frame"
    num.put("frame:med:iltv", thousands(int(frames["P2|media"]["frames"]["tg_iltv_en"])))
    num.put("frame:med:jpost", thousands(int(frames["P2|media"]["frames"]["tg_jpost_en"])))
    files[OUT_CSV / "frames.csv"] = csv_text(
        ["stratum", "label", "platform", "raw", "kept", "removed_IC1", "removed_IC2", "removed_IC3", "removed_IC4",
         "removed_IC5", "clusters", "first_day", "last_day", "ordinary_cell_N", "ordinary_cell_n", "flagged_cell_N",
         "flagged_cell_n", "n_coded", "n_eff_kish"], frame_rows)

    # ---- prevalence --------------------------------------------------------------------------
    prev_rows: list[list[Any]] = []
    tab_prev: list[str] = []
    prior_mean_zero: set[str] = set()
    for k in keys:
        st, c = post["strata"][k], CODE[k]
        top, bottom = [f"{ROW[k]} ({int(st['n_coded'])})"], [""]
        for t in THEMES:
            p = st["prevalence"][t]
            lo, hi = float(p["ci95"][0]), float(p["ci95"][1])
            x = int(p["coded_positives"])
            num.put(f"prev:{c}:{t}:dw", share(float(p["design_weighted"])))
            num.put(f"prev:{c}:{t}:pm", share(float(p["mean"])))
            num.put(f"prev:{c}:{t}:pm3", dec(float(p["mean"]), 3))
            num.put(f"prev:{c}:{t}:lo", share(lo))
            num.put(f"prev:{c}:{t}:hi", share(hi))
            num.put(f"prev:{c}:{t}:x", str(x))
            if x == 0:
                prior_mean_zero.add(dec(float(p["mean"]), 3))
            prev_rows.append([k, ROW[k], t, x, int(st["n_coded"]), p["design_weighted"], p["mean"], lo, hi,
                              Fraction(int(p["box_counts"][0]), int(st["frame_size"])).__float__(),
                              Fraction(int(p["box_counts"][1]), int(st["frame_size"])).__float__()])
            top.append(f"{share_tab(float(p['design_weighted']))}\\,{{\\scriptsize({x})}}")
            bottom.append(f"{{\\scriptsize {share_tab(float(p['mean']))} [{share_tab(lo)},\\,{share_tab(hi)}]}}")
        tab_prev.append(" & ".join(top) + "\\\\")
        tab_prev.append(" & ".join(bottom) + "\\\\[2pt]")
        for s in ("pal", "isr", "both", "neither"):
            z = st["stance"][s]
            num.put(f"stance:{c}:{s}:dw", share(float(z["design_weighted"])))
            num.put(f"stance:{c}:{s}:pm", share(float(z["mean"])))
            num.put(f"stance:{c}:{s}:lo", share(float(z["ci95"][0])))
            num.put(f"stance:{c}:{s}:hi", share(float(z["ci95"][1])))
            prev_rows.append([k, ROW[k], f"stance={s}", int(z["coded"]), int(st["n_coded"]), z["design_weighted"],
                              z["mean"], z["ci95"][0], z["ci95"][1], "", ""])
    num.put("prior:zero:lo", min(prior_mean_zero))
    num.put("prior:zero:hi", max(prior_mean_zero))
    files[OUT_CSV / "prevalence.csv"] = csv_text(
        ["stratum", "label", "code", "coded_positives", "n_coded", "design_weighted", "posterior_mean", "ci95_low",
         "ci95_high", "box_low", "box_high"], prev_rows)

    # ---- contrasts ---------------------------------------------------------------------------
    con_rows: list[list[Any]] = []
    above: dict[str, list[tuple[str, str, str, float]]] = {name: [] for name, _ in LEVELS}
    robust: dict[str, int] = {name: 0 for name, _ in LEVELS}
    n_contrasts = 0
    for name, body in post["contrasts"].items():
        a, b = name.split(" minus ")
        pk = pair_key(a, b)
        for t in THEMES:
            r, r2 = body[t], post2["contrasts"][name][t]
            n_contrasts += 1
            lc = r["largest_cells"]
            fields = {"pJ": r["p_gt0"], "pU": r["p_gt0_uniform_prior"], "pPlo": r["p_gt0_process_reading_bounds"][0],
                      "pPhi": r["p_gt0_process_reading_bounds"][1], "pA": r["p_gt0_if_one_positive_fewer_in_a"],
                      "pB": r["p_gt0_if_one_positive_more_in_b"], "pR": r2["p_gt0"], "pRU": r2["p_gt0_uniform_prior"]}
            for f, v in fields.items():
                num.put(f"con:{pk}:{t}:{f}", "n/a" if v is None else prob(float(v)))
                num.put(f"con:{pk}:{t}:{f}4", "n/a" if v is None else prob(float(v), 4))
            num.put(f"con:{pk}:{t}:diff", share(float(r["diff_mean"])))
            num.put(f"con:{pk}:{t}:lo", share(float(r["diff_ci95"][0])))
            num.put(f"con:{pk}:{t}:hi", share(float(r["diff_ci95"][1])))
            num.put(f"con:{pk}:{t}:fisher", prob(float(lc["fisher_one_sided_p"]), 3))
            num.put(f"con:{pk}:{t}:fisherfrac", str(lc["fisher_exact"]))
            num.put(f"con:{pk}:{t}:cells", f"{lc['a'][0]}/{lc['a'][1]} against {lc['b'][0]}/{lc['b'][1]}")
            r2c = r2["largest_cells"]
            num.put(f"con:{pk}:{t}:cellsR", f"{r2c['a'][0]}/{r2c['a'][1]} against {r2c['b'][0]}/{r2c['b'][1]}")
            num.put(f"con:{pk}:{t}:fisherR", prob(float(r2c["fisher_one_sided_p"]), 3))
            con_rows.append([a, b, t, r["diff_mean"], r["diff_ci95"][0], r["diff_ci95"][1], r["p_gt0"], r["p_gt0_uniform_prior"],
                             r["p_gt0_process_reading_bounds"][0], r["p_gt0_process_reading_bounds"][1],
                             r["p_gt0_if_one_positive_fewer_in_a"], r["p_gt0_if_one_positive_more_in_b"], r2["p_gt0"],
                             r2["p_gt0_uniform_prior"], f"{lc['a'][0]}/{lc['a'][1]}", f"{lc['b'][0]}/{lc['b'][1]}",
                             lc["fisher_one_sided_p"], lc["fisher_exact"]])
            readings = [float(v) for v in fields.values() if v is not None]
            for lname, lev in LEVELS:
                if Fraction(str(r["p_gt0"])) > lev:
                    above[lname].append((a, b, t, float(r["p_gt0"])))
                    if all(Fraction(str(v)) > lev for v in readings):
                        robust[lname] += 1
    files[OUT_CSV / "contrasts.csv"] = csv_text(
        ["a", "b", "theme", "diff_mean", "diff_ci95_low", "diff_ci95_high", "p_jeffreys", "p_uniform_prior",
         "p_process_low", "p_process_high", "p_one_positive_fewer_in_a", "p_one_positive_more_in_b",
         "p_jeffreys_second_round_codes", "p_uniform_second_round_codes", "ordinary_cell_a", "ordinary_cell_b",
         "fisher_one_sided_p", "fisher_exact"], con_rows)
    num.put("con:count", str(n_contrasts))
    for lname, _lev in LEVELS:
        num.put(f"con:above:{lname}", str(len(above[lname])))
        num.put(f"con:robust:{lname}", str(robust[lname]))
        num.put(f"con:above:{lname}:media", str(sum(1 for a, b, _t, _p in above[lname] if "P2|media" in (a, b))))

    def contrast_row(a: str, b: str, t: str, label: str) -> str:
        pk = pair_key(a, b)
        g = num.items
        return (f"{label} & {g[f'con:{pk}:{t}:diff']} [{g[f'con:{pk}:{t}:lo']},\\,{g[f'con:{pk}:{t}:hi']}] & "
                f"{g[f'con:{pk}:{t}:pJ4']} & {g[f'con:{pk}:{t}:pU4']} & {g[f'con:{pk}:{t}:pPlo4']} & "
                f"{g[f'con:{pk}:{t}:pA4']} & {g[f'con:{pk}:{t}:pB4']} & {g[f'con:{pk}:{t}:pR4']} & "
                f"{g[f'con:{pk}:{t}:fisher']}\\\\")

    tab_con = [contrast_row("P3|scrape", "P2|scrape", "T4", "T4: r/Palestine $-$ r/Israel"), "\\midrule"]
    media_rows = sorted(((a, b, t, p) for a, b, t, p in above["119"] if b == "P2|media"), key=lambda z: -z[3])
    for a, b, t, _p in media_rows:
        tab_con.append(contrast_row(a, b, t, f"{t}: {ROW[a]} $-$ media"))
    tab_con.append(contrast_row("P1|scrape", "P2|media", "T2", "T2: Gaza-side news channel $-$ media"))
    tab_con.append("\\midrule")
    t3 = sorted(((b, float(post["contrasts"][f"P2|open:gramgrin minus {b}"]["T3"]["p_gt0"])) for b in keys if b != "P2|open:gramgrin"),
                key=lambda z: z[1])
    tab_con.append(contrast_row("P2|open:gramgrin", t3[0][0], "T3", f"T3: right-wing Telegram $-$ {ROW[t3[0][0]]}"))
    num.put("con:rwT3:min", prob(t3[0][1], 4))
    num.put("con:rwT3:max", prob(t3[-1][1], 4))
    t3r = [float(post2["contrasts"][f"P2|open:gramgrin minus {b}"]["T3"]["p_gt0"]) for b in keys if b != "P2|open:gramgrin"]
    num.put("con:rwT3:minR", prob(min(t3r), 4))
    num.put("con:rwT3:maxR", prob(max(t3r), 4))
    t3u = [float(post["contrasts"][f"P2|open:gramgrin minus {b}"]["T3"]["p_gt0_uniform_prior"]) for b in keys if b != "P2|open:gramgrin"]
    num.put("con:rwT3:minU", prob(min(t3u), 4))
    num.put("con:rwT3:maxU", prob(max(t3u), 4))
    num.put("con:media:n119", str(len(media_rows)))
    # Who stands above the media channels in the contrasts that clear 119/120: frames of comments and
    # replies (Reddit, X), the corpus of partisan channels, or the other news channel.
    kinds = {"P2|scrape": "comments", "P3|scrape": "comments", "P3|open:wdj1995": "comments",
             "P2|open:gramgrin": "partisan", "P1|scrape": "news"}
    assert len(media_rows) == len(above["119"]), "a contrast above 119/120 does not have the media channels second"
    assert all(t in ("T1", "T2") for _a, _b, t, _p in media_rows), "a contrast above 119/120 is not on T1 or T2"
    for kind in ("comments", "partisan", "news"):
        num.put(f"con:media:119:{kind}", str(sum(1 for a, _b, _t, _p in media_rows if kinds[a] == kind)))

    # ---- divergence --------------------------------------------------------------------------
    pair_rows: list[list[Any]] = []
    d_dw: list[float] = []
    proj_hi: list[float] = []
    for name, p in post["pairs"].items():
        a, b = name.split(" vs ")
        pk = pair_key(a, b)
        num.put(f"pair:{pk}:D", dec(float(p["D_at_design_weighted"]), 3))
        num.put(f"pair:{pk}:sqrtD", dec(float(p["sqrtD_at_design_weighted"]), 2))
        num.put(f"pair:{pk}:hi", dec(float(p["D_projection_interval"][1]), 3))
        assert float(p["D_projection_interval"][0]) == 0.0, name
        d_dw.append(float(p["D_at_design_weighted"]))
        proj_hi.append(float(p["D_projection_interval"][1]))
        pair_rows.append([a, b, p["D_at_design_weighted"], p["sqrtD_at_design_weighted"], p["D_at_posterior_means"],
                          p["D_posterior_mean"], p["D_projection_interval"][0], p["D_projection_interval"][1],
                          p["box_joint_posterior_probability"], p["projection_interval_posterior_probability"]])
    num.put("pair:count", str(len(pair_rows)))
    num.put("pair:D:min", dec(min(d_dw), 3))
    num.put("pair:D:max", dec(max(d_dw), 3))
    num.put("pair:sqrtD:min", dec(math.sqrt(min(d_dw)), 2))
    num.put("pair:sqrtD:max", dec(math.sqrt(max(d_dw)), 2))
    num.put("pair:hi:min", dec(min(proj_hi), 2))
    num.put("pair:hi:max", dec(max(proj_hi), 2))
    files[OUT_CSV / "divergence.csv"] = csv_text(
        ["a", "b", "D_at_design_weighted", "sqrtD_at_design_weighted", "D_at_posterior_means", "D_posterior_mean",
         "D_projection_low", "D_projection_high", "box_joint_posterior_probability",
         "projection_interval_posterior_probability"], pair_rows)
    odd_rows: list[list[Any]] = []
    for name, votes in post["triples"].items():
        members = name.split(" / ")
        for m in members:
            odd_rows.append([name, m, votes[m], post2["triples"][name][m], post["triple_ties"][name]])
    files[OUT_CSV / "odd_one_out.csv"] = csv_text(
        ["triple", "stratum", "vote_share", "vote_share_second_round_codes", "tied_draws"], odd_rows)
    main = post["triples"][" / ".join(MAIN_TRIPLE)]
    main2 = post2["triples"][" / ".join(MAIN_TRIPLE)]
    for m in MAIN_TRIPLE:
        num.put(f"odd:{CODE[m]}", share(float(main[m])))
        num.put(f"odd:{CODE[m]}:R", share(float(main2[m])))
    num.put("odd:ties", str(sum(int(v) for v in post["triple_ties"].values())))
    num.put("draws", thousands(int(post["method"]["draws"])))

    # ---- agreement and stability -------------------------------------------------------------
    ag_rows: list[list[Any]] = []
    fields7 = (*THEMES, "stance")
    for f in fields7:
        dw = agree["design_weighted"]["all strata"][f]
        num.put(f"kappa:{f}", dec(float(agree[f]["kappa"]), 2))
        num.put(f"kappa:dw:{f}", dec(float(dw["kappa"]), 2))
        num.put(f"kappa:r2:{f}", dec(float(agree2[f]["kappa"]), 2))
        num.put(f"stab:{f}:agree", dec(float(stab[f]["agreement"]), 2))
        num.put(f"stab:{f}:kappa", dec(float(stab[f]["kappa"]), 2))
        ag_rows.append([f, agree[f]["kappa"], agree[f]["agreement"], dw["kappa"], dw["agreement"], agree2[f]["kappa"],
                        agree2[f]["agreement"], stab[f]["kappa"], stab[f]["agreement"]])
    files[OUT_CSV / "agreement.csv"] = csv_text(
        ["code", "kappa_all", "agreement_all", "kappa_design_weighted", "agreement_design_weighted", "kappa_round2",
         "agreement_round2", "kappa_test_retest", "agreement_test_retest"], ag_rows)
    kt = [float(agree[t]["kappa"]) for t in THEMES]
    kd = [float(agree["design_weighted"]["all strata"][t]["kappa"]) for t in THEMES]
    num.put("kappa:themes:min", dec(min(kt), 2))
    num.put("kappa:themes:max", dec(max(kt), 2))
    num.put("kappa:dw:themes:min", dec(min(kd), 2))
    num.put("kappa:dw:themes:max", dec(max(kd), 2))
    num.put("agree:n", str(int(agree["n"])))
    num.put("agree:disagreements", str(int(agree["n_disagreements"])))
    num.put("agree:r2:n", str(int(agree2["n"])))
    num.put("agree:r2:disagreements", str(int(agree2["n_disagreements"])))
    num.put("stab:n", str(int(stab["n"])))
    num.put("stab:changed", str(int(stab["items_with_any_change"])))
    for k in ("P1|scrape", "P2|media"):
        num.put(f"kappa:dw:{CODE[k]}:stance", dec(float(agree["design_weighted"][k]["stance"]["kappa"]), 2))
    within = [float(agree["design_weighted"][k][t]["kappa"]) for k in keys for t in THEMES]
    num.put("kappa:dw:within:cells", str(len(within)))
    num.put("kappa:dw:within:zero", str(sum(1 for v in within if v <= 0.0)))
    num.put("kappa:dw:within:below70", str(sum(1 for v in within if v < 0.7)))
    st_rows = [[k, ch, n] for k, d in stab["changes_by_stratum"].items() for ch, n in d.items()]
    files[OUT_CSV / "recode_changes.csv"] = csv_text(["stratum", "change", "posts"], st_rows)

    # ---- classifier validation ---------------------------------------------------------------
    se = [float(v[0]) for s in clf["validation"].values() for v in s["se_sp"].values() if not math.isnan(float(v[0]))]
    num.put("clf:cells", str(len(se)))
    num.put("clf:below50", str(sum(1 for v in se if v < 0.5)))
    num.put("clf:below25", str(sum(1 for v in se if v < 0.25)))
    inadm = [s for s, body in clf["prevalence"].items() if any(not bool(v["admissible"]) for v in body.values())]
    num.put("clf:strata", str(len(clf["prevalence"])))
    num.put("clf:strata:inadmissible", str(len(inadm)))
    for k, t in (("P3|scrape", "T1"), ("P3|scrape", "T4"), ("P3|open:wdj1995", "T4")):
        num.put(f"clf:se:{CODE[k]}:{t}", dec(float(clf["validation"][k]["se_sp"][t][0]), 2))

    # ---- coverage study ----------------------------------------------------------------------
    cov_rows: list[list[Any]] = []
    scen = {"equal strata": "eq", "T4 higher in the second stratum": "t4", "boundary themes": "zero",
            "third stratum an outlier": "out"}
    for r in cov["runs"]:
        s = scen[r["scenario"]]
        d = "pilot" if r["design"].startswith("pilot") else "planned"
        base = f"cov:{s}:{d}"
        ic = [float(v) for v in r["interval_coverage"].values()]
        num.put(f"{base}:int:min", prob(min(ic)))
        num.put(f"{base}:int:max", prob(max(ic)))
        for t in THEMES:
            num.put(f"{base}:int:{t}", prob(float(r["interval_coverage"][t])))
        num.put(f"{base}:box", prob(float(r["box_coverage"])))
        num.put(f"{base}:proj", prob(float(r["projection_coverage"])))
        num.put(f"{base}:projhi", dec(float(r["projection_mean_upper_D"]), 2))
        num.put(f"{base}:trueD", dec(float(r["true_D_first_second"]), 4))
        rr = r["rule_rate_second_above_first"]
        for lname in ("0.95", "0.975", "79/80", "119/120", "239/240"):
            lk = lname.replace("0.", "").replace("/", "of")
            num.put(f"{base}:any:{lk}", prob(float(rr["jeffreys"][lname]["any_theme"])))
            num.put(f"{base}:anyU:{lk}", prob(float(rr["uniform"][lname]["any_theme"])))
            num.put(f"{base}:either:{lk}", prob(float(r["rule_rate_either_direction_any_theme"][lname])))
            num.put(f"{base}:T4:{lk}", prob(float(rr["jeffreys"][lname]["per_theme"]["T4"])))
            num.put(f"{base}:T4U:{lk}", prob(float(rr["uniform"][lname]["per_theme"]["T4"])))
            cov_rows.append([r["scenario"], d, lname, rr["jeffreys"][lname]["any_theme"], rr["uniform"][lname]["any_theme"],
                             r["rule_rate_either_direction_any_theme"][lname], rr["jeffreys"][lname]["per_theme"]["T4"],
                             rr["uniform"][lname]["per_theme"]["T4"]])
        num.put(f"{base}:fisherT4", prob(float(r["fisher_ordinary_cells"]["per_theme_p_below_0.05"]["T4"])))
        o = r["odd_one_out"]
        for qn in ("q05", "q50", "q75", "q95"):
            num.put(f"{base}:vote:{qn}", dec(float(o["largest_vote_quantiles"][qn]), 2))
        num.put(f"{base}:vote:third", dec(float(o["share_named_odd"]["third"]), 3))
        num.put(f"{base}:vote:second", dec(float(o["share_named_odd"]["second"]), 3))
        num.put(f"{base}:vote:trueD13", dec(float(o["true_D"]["first_third"]), 4))
        num.put(f"{base}:vote:trueD12", dec(float(o["true_D"]["first_second"]), 4))
    num.put("cov:reps", thousands(int(cov["runs"][0]["replicates"])))
    assert len({int(r["replicates"]) for r in cov["runs"]}) == 1 and len({int(r["odd_one_out"]["replicates"]) for r in cov["runs"]}) == 1
    boxes = [float(r["box_coverage"]) for r in cov["runs"]]
    num.put("cov:box:min", prob(min(boxes)))
    num.put("cov:box:max", prob(max(boxes)))
    num.put("cov:proj:min", prob(min(float(r["projection_coverage"]) for r in cov["runs"])))
    num.put("cov:runs", str(len(cov["runs"])))
    num.put("cov:cellsize:ordinary", thousands(int(cov["cell_sizes"][0])))
    num.put("cov:cellsize:flagged", thousands(int(cov["cell_sizes"][1])))
    num.put("cov:votereps", str(int(cov["runs"][0]["odd_one_out"]["replicates"])))
    by = {(scen[r["scenario"]], "pilot" if r["design"].startswith("pilot") else "planned"): r for r in cov["runs"]}
    num.put("cov:t4:pilot:shareA", dec(float(by[("t4", "pilot")]["true_share_first"][3]), 3))
    num.put("cov:t4:pilot:shareB", dec(float(by[("t4", "pilot")]["true_share_second"][3]), 3))
    files[OUT_CSV / "coverage_rule_rates.csv"] = csv_text(
        ["scenario", "design", "threshold", "any_theme_one_direction_jeffreys", "any_theme_one_direction_uniform",
         "any_theme_either_direction_jeffreys", "T4_second_above_first_jeffreys", "T4_second_above_first_uniform"],
        cov_rows)
    tab_cov: list[str] = []
    g = num.items
    for (sc, lab) in (("eq", "equal strata"), ("t4", "T4 higher in one stratum"), ("zero", "themes absent from a cell"),
                      ("out", "one stratum an outlier")):
        for d in ("pilot", "planned"):
            b = f"cov:{sc}:{d}"
            tab_cov.append(f"{lab if d == 'pilot' else ''} & {d} & {g[b + ':int:min']}--{g[b + ':int:max']} & {g[b + ':box']} & "
                           f"{g[b + ':proj']} & {g[b + ':projhi']} & {g[b + ':vote:q50']} & {g[b + ':vote:q95']}\\\\")
    tab_rule: list[str] = []
    for lk, lab in (("95", "0.95"), ("975", "0.975"), ("79of80", "79/80"), ("119of120", "119/120"), ("239of240", "239/240")):
        cells = [lab]
        for d in ("pilot", "planned"):
            cells += [g[f"cov:eq:{d}:any:{lk}"], g[f"cov:eq:{d}:either:{lk}"], g[f"cov:t4:{d}:T4:{lk}"], g[f"cov:t4:{d}:T4U:{lk}"]]
        tab_rule.append(" & ".join(cells) + "\\\\")

    # ---- thresholds --------------------------------------------------------------------------
    for lname, lev in LEVELS:
        num.put(f"level:{lname}", dec(float(lev), 4))
    num.put("box:level", f"{Fraction(str(post['method']['box_level_per_coordinate'])).limit_denominator(1000)}")

    # ---- target and act axes (a subsequent coding refinement; exploratory) ---------------------
    ta = read("target_act_exploratory.json")
    assert set(ta["strata"]) == set(keys), "strata in target_act_exploratory.json differ from the table order"
    tgts, acts = ("G", "O", "L", "N", "A"), ("A0", "A1", "A2", "A3")
    f_elim, f_arm = "eliminationist (A3 & G)", "armed struggle vs organization (O & A2)"
    num.put("ta:posts", str(int(ta["agreement"]["posts"])))
    num.put("ta:disputed", str(int(ta["agreement"]["disputed_posts"])))
    num.put("ta:agree:target", dec(100 * float(ta["agreement"]["target"]["agreement"]), 1))
    num.put("ta:agree:act", dec(100 * float(ta["agreement"]["act"]["agreement"]), 1))
    num.put("ta:kappa:target", dec(float(ta["agreement"]["target"]["kappa"]), 2))
    num.put("ta:kappa:act", dec(float(ta["agreement"]["act"]["kappa"]), 2))
    tab_tac: list[str] = []
    tab_taf: list[str] = []
    ta_c_rows: list[list[Any]] = []
    ta_f_rows: list[list[Any]] = []
    for k in keys:
        st, c = ta["strata"][k], CODE[k]
        n = int(st["n_coded"])
        assert sum(int(st["target"].get(t, 0)) for t in tgts) == n == sum(int(st["act"].get(a, 0)) for a in acts), k
        num.put(f"ta:{c}:n", str(n))
        for t in tgts:
            num.put(f"ta:{c}:tgt:{t}", str(int(st["target"].get(t, 0))))
        for a in acts:
            num.put(f"ta:{c}:act:{a}", str(int(st["act"].get(a, 0))))
        cells_t = [str(int(st["target"].get(t, 0))) for t in tgts]
        cells_a = [str(int(st["act"].get(a, 0))) for a in acts]
        tab_tac.append(" & ".join([ROW[k], str(n)] + cells_t + cells_a) + r"\\")
        ta_c_rows.append([k, n] + cells_t + cells_a)
        fl: list[str] = []
        for tag, fkey in (("elim", f_elim), ("arm", f_arm)):
            f = st[fkey]
            lo, hi = (float(x) for x in f["ci95"])
            num.put(f"ta:{c}:{tag}:n", str(int(f["coded"])))
            num.put(f"ta:{c}:{tag}:pm", dec(float(f["mean"]), 3))
            num.put(f"ta:{c}:{tag}:lo", dec(lo, 3))
            num.put(f"ta:{c}:{tag}:hi", dec(hi, 3))
            fl += [str(int(f["coded"])), f"{dec(float(f['mean']), 3)} [{dec(lo, 3)}, {dec(hi, 3)}]"]
        tab_taf.append(" & ".join([ROW[k]] + fl) + r"\\")
        ta_f_rows.append([k] + fl)
        for th in ("T3", "T4"):
            num.put(f"ta:{c}:{th}:n", str(int(st[f"{th}_positive_coded"])))
            for pair, cnt in st[f"{th}_by_target_act"].items():
                num.put(f"ta:{c}:{th}:{pair.replace('/', '')}", str(int(cnt)))
    files[OUT_CSV / "target_act_counts.csv"] = csv_text(["stratum", "coded"] + [f"target_{t}" for t in tgts] + list(acts), ta_c_rows)
    files[OUT_CSV / "target_act_flags.csv"] = csv_text(
        ["stratum", "eliminationist_coded", "eliminationist_mean_ci95", "armed_vs_organization_coded", "armed_vs_organization_mean_ci95"],
        ta_f_rows)

    # ---- larger random sample: target/act, structural and register passes (exploratory) --------
    ls = read("larger_sample.json")
    LS = (("r/Palestine", "rp", "r/Palestine"), ("r/Israel", "ri", "r/Israel"))
    num.put("ls:n", str(int(ls["agreement"]["posts"])))
    num.put("ls:seed", str(ls["design"].split("seed ")[1]))
    num.put("ls:agree:target", dec(100 * float(ls["agreement"]["target"]["agreement"]), 1))
    num.put("ls:agree:act", dec(100 * float(ls["agreement"]["act"]["agreement"]), 1))
    num.put("ls:kappa:target", dec(float(ls["agreement"]["target"]["kappa"]), 2))
    num.put("ls:kappa:act", dec(float(ls["agreement"]["act"]["kappa"]), 2))
    num.put("ls:disputed", str(int(ls["agreement"]["disputed_posts"])))
    num.put("ls:regsplit", str(int(ls["agreement"]["register_split_posts"])))
    num.put("ls:vesplit", str(int(ls["agreement"]["euphemism_split_posts"])))

    def est(d: dict[str, Any]) -> tuple[str, str]:
        m, lo, hi = (float(v) for v in d["mean_lo_hi"])
        return str(int(d["x"])), f"{dec(m, 3)} [{dec(lo, 3)}, {dec(hi, 3)}]"

    tab_ls_ta: list[str] = []
    tab_ls_st: list[str] = []
    tab_ls_rg: list[str] = []
    ls_rows: list[list[Any]] = []
    for fk, c, row in LS:
        fr = ls["frames"][fk]
        num.put(f"ls:{c}:n", str(int(fr["n"])))
        num.put(f"ls:{c}:N", thousands(int(fr["N"])))
        for t in tgts:
            num.put(f"ls:{c}:tgt:{t}", str(int(fr["target"].get(t, 0))))
        for a in acts:
            num.put(f"ls:{c}:act:{a}", str(int(fr["act"].get(a, 0))))
        tcells: list[str] = []
        for tag, key in (("elim", "elim"), ("arm", "armed"), ("a3", "any_A3")):
            lx, le = est(fr[key])
            num.put(f"ls:{c}:{tag}:x", lx)
            num.put(f"ls:{c}:{tag}:est", le)
            tcells += [lx, le]
        tab_ls_ta.append(" & ".join([row, str(int(fr["n"]))] + tcells[:5]) + r"\\")
        ls_rows.append([fk, "targetact"] + tcells)
        for t in tgts:
            num.put(f"ls:{c}:a3t:{t}", str(int(fr["A3_by_target"].get(t, 0))))
        cs: list[str] = []
        for fld in ("I1", "I2", "I3", "P1", "P2", "P3", "W1", "V", "E", "C", "SoS"):
            lx, le = est(fr["struct"][fld])
            num.put(f"ls:{c}:{fld}:x", lx)
            num.put(f"ls:{c}:{fld}:est", le)
            if fld in ("I1", "I2", "I3", "P2", "V", "SoS"):
                cs.append(lx)
        for pk, pv in fr["permission"].items():
            num.put(f"ls:{c}:perm:{pk}", str(int(pv)))
        for pk, pv in fr["levels"].items():
            num.put(f"ls:{c}:lv:{pk}", str(int(pv)))
        eu = fr["euphemism"]
        for fld in ("VE", "SoS2"):
            lx, le = est(eu[fld])
            num.put(f"ls:{c}:{fld}:x", lx)
            num.put(f"ls:{c}:{fld}:est", le)
        num.put(f"ls:{c}:VE_adds", str(int(eu["VE_adds_to_SoS"])))
        num.put(f"ls:{c}:VE_I2", str(int(eu["VE_with_I2"])))
        num.put(f"ls:{c}:VE_notV", str(int(eu["VE_not_V"])))
        for side, sk in (("ISR", "isr"), ("PAL", "pal")):
            if c == "rp":
                sd = ls["seeded_euphemism"][side]
                num.put(f"ls:seed:{sk}:items", str(int(sd["coded_items"])))
                num.put(f"ls:seed:{sk}:both", str(int(sd["VE_both"])))
                num.put(f"ls:seed:{sk}:either", str(int(sd["VE_either"])))
                num.put(f"ls:seed:{sk}:V", str(int(sd["V_coder1"])))
                num.put(f"ls:seed:{sk}:ben", str(int(sd["benign_VE_either"])))
        for ov in ("I1_in_V", "I2_in_V", "I2_or_elim", "elim_without_I2"):
            num.put(f"ls:{c}:ov:{ov}", str(int(fr["struct_overlap"][ov])))
        tab_ls_st.append(" & ".join([row] + cs) + r"\\")
        ls_rows.append([fk, "structural"] + cs)
        cr: list[str] = []
        for fld in ("K1", "K1H", "K2_any", "K2H_any", "K3", "K3H", "K4", "K4H"):
            lx, le = est(ls["frames"][fk]["register"][fld])
            lab = {"K2_any": "K2", "K2H_any": "K2H"}.get(fld, fld)
            num.put(f"ls:{c}:{lab}:x", lx)
            if lab in ("K2", "K2H"):
                num.put(f"ls:{c}:{lab}:est", le)
            cr.append(lx)
        for ent in ("ISR", "PAL", "OTH", "G"):
            num.put(f"ls:{c}:K2e:{ent}", str(int(fr["register_K2_by_entity"][ent])))
            num.put(f"ls:{c}:K2He:{ent}", str(int(fr["register_K2H_by_entity"][ent])))
        for fld in ("any_K", "any_K_H"):
            num.put(f"ls:{c}:{fld}", str(int(fr["register_other"][fld])))
        for fld in ("K1", "K2", "K3", "K4"):
            num.put(f"ls:{c}:harsh:{fld}", str(int(fr["register_other"]["harsh_adds"][fld])))
        num.put(f"ls:{c}:K1_I", str(int(fr["register_other"]["K1_with_I1or_I2"])))
        num.put(f"ls:{c}:K1_V", str(int(fr["register_other"]["K1_with_V"])))
        cr += [str(int(fr["register_other"]["any_K"])), str(int(fr["register_other"]["any_K_H"]))]
        tab_ls_rg.append(" & ".join([row] + cr) + r"\\")
        ls_rows.append([fk, "register"] + cr)
    files[OUT_CSV / "larger_sample_counts.csv"] = csv_text(["frame", "pass", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11"],
                                                            [r + [""] * (13 - len(r)) for r in ls_rows])

    tables = ["% Generated by quant/make_tables.py from quant/results/*.json. Do not edit.",
              r"\newcommand{\quantframesrows}{%", *tab_frames, "}",
              r"\newcommand{\quantprevrows}{%", *tab_prev, "}",
              r"\newcommand{\quantcontrastrows}{%", *tab_con, "}",
              r"\newcommand{\quantcoveragerows}{%", *tab_cov, "}",
              r"\newcommand{\quantrulerows}{%", *tab_rule, "}",
              r"\newcommand{\quanttargetcountrows}{%", *tab_tac, "}",
              r"\newcommand{\quanttargetflagrows}{%", *tab_taf, "}",
              r"\newcommand{\quantlstargetrows}{%", *tab_ls_ta, "}",
              r"\newcommand{\quantlsstructrows}{%", *tab_ls_st, "}",
              r"\newcommand{\quantlsregisterrows}{%", *tab_ls_rg, "}"]
    files[OUT_CSV / "quant_tables.tex"] = "\n".join(tables) + "\n"
    # the same posts coded again under the rules of study E1 (Appendix D.10)
    rh = read("rehearsal_e1.json")
    num.put("rh:posts", str(int(rh["posts"])))
    num.put("rh:agree", str(int(rh["agree_posts_eliminationist"])))
    num.put("rh:settled", str(int(rh["settled_by_third_coder"])))
    for code, sub in (("rp", "r/Palestine"), ("ri", "r/Israel")):
        rr = rh[sub]
        mean, low, high = (float(v) for v in rr["estimate"])
        num.put(f"rh:{code}:n", str(int(rr["n"])))
        num.put(f"rh:{code}:x", str(int(rr["eliminationist"])))
        num.put(f"rh:{code}:broad", str(int(rr["broad"])))
        num.put(f"rh:{code}:earlier", str(int(rr["earlier_rules"])))
        num.put(f"rh:{code}:lost", str(int(rr["earlier_rules"]) - int(rr["in_both"])))
        num.put(f"rh:{code}:gained", str(int(rr["eliminationist"]) - int(rr["in_both"])))
        num.put(f"rh:{code}:est", f"{dec(mean, 3)} [{dec(low, 3)}, {dec(high, 3)}]")
    files[OUT_CSV / "quant_numbers.tex"] = num.tex()
    return files


def stale(files: dict[Path, str]) -> list[Path]:
    return [p for p, text in files.items() if not p.exists() or p.read_text(encoding="utf-8") != text]


def main(argv: list[str]) -> int:
    files = build()
    if "--check" in argv:
        bad = stale(files)
        for p in bad:
            print(f"stale: {p.relative_to(PAPER)}")
        return 1 if bad else 0
    OUT_CSV.mkdir(exist_ok=True)
    for p, text in files.items():
        p.write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} files: " + ", ".join(str(p.relative_to(PAPER)) for p in files))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
