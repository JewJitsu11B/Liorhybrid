#!/usr/bin/env python3
"""Quantitative figures from the committed aggregate results (quant/results/*.json).

Writes, as .pdf and .png in figs/:
  quant_prevalence    design-weighted theme prevalence with 95% posterior intervals, six strata
  quant_contrasts     posterior probability of each reported contrast under every reading
  quant_divergence    pairwise sqrt(D) with projection intervals; the odd-one-out vote and its null range
  quant_reliability   coder agreement and stability; interval coverage; rule rates under equal strata

Reads only aggregates; no raw text. Run from anywhere: python3 -I quant/make_quant_figs.py

Colour carries the side of a stratum (three validated categorical slots); identity is always given by
a row label as well, and the readings in quant_contrasts are told apart by marker shape, not colour.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIGS = HERE.parent / "figs"

SIDE = {"G": "#257de0", "I": "#f47230", "W": "#00b894"}  # validated: all pairs, light surface
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#8a8a8a"

# key, row label, short label, side, kind ("frame" scraped, "open" benchmark corpus, "media" added later)
STRATA: tuple[tuple[str, str, str, str, str], ...] = (
    ("P1|scrape", "Gaza-side news channel", "Gaza-side", "G", "frame"),
    ("P2|scrape", "r/Israel", "r/Israel", "I", "frame"),
    ("P3|scrape", "r/Palestine", "r/Palestine", "W", "frame"),
    ("P2|media", "Israeli media channels", "IL media", "I", "media"),
    ("P2|open:gramgrin", "Israeli right-wing Telegram", "IL right TG", "I", "open"),
    ("P3|open:wdj1995", "Western X replies", "X replies", "W", "open"),
)
SHORT = {k: s for k, _l, s, _side, _kind in STRATA}
THEMES = (("T1", "T1 material conditions"), ("T2", "T2 leadership accountability"),
          ("T3", "T3 armed-struggle valorization"), ("T4", "T4 collective delegitimization"),
          ("T5", "T5 ordinary life / coexistence"), ("T6", "T6 contest over standing"))
MAIN = ("P1|scrape", "P2|scrape", "P3|scrape")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["FreeSerif", "DejaVu Serif"], "font.size": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0, "pdf.fonttype": 42,
    "axes.spines.top": False, "mathtext.fontset": "stix", "axes.spines.right": False, "legend.frameon": False,
})


def load(name: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((RES / name).read_text(encoding="utf-8"))
    return out


def save(fig: Figure, stem: str) -> None:
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def stratum_marker(ax: Axes, x: float, y: float, side: str, kind: str) -> None:
    c = SIDE[side]
    ax.plot([x], [y], marker="s" if kind == "media" else "o", ms=5.0, mec=c, mew=1.3,
            mfc="white" if kind == "open" else c, zorder=3, ls="")


def stratum_legend() -> list[Line2D]:
    h = [Line2D([], [], color=SIDE[s], lw=1.6, label=lab) for s, lab in
         (("G", "Gaza side"), ("I", "Israeli side"), ("W", "Western pro-Palestinian"))]
    h += [Line2D([], [], ls="", marker="o", ms=5, mfc=INK2, mec=INK2, label="scraped frame"),
          Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK2, mew=1.2, label="open benchmark corpus"),
          Line2D([], [], ls="", marker="s", ms=5, mfc=INK2, mec=INK2, label="added after first results")]
    return h


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def fig_prevalence() -> None:
    post = load("posterior.json")
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.3), sharey=True)
    ys = list(range(len(STRATA)))[::-1]
    for ax, (t, title) in zip(axes.flat, THEMES):
        for y, (key, _lab, _short, side, kind) in zip(ys, STRATA):
            p = post["strata"][key]["prevalence"][t]
            lo, hi = float(p["ci95"][0]), float(p["ci95"][1])
            ax.plot([lo, hi], [y, y], color=SIDE[side], lw=1.6, solid_capstyle="round", zorder=2)
            stratum_marker(ax, float(p["design_weighted"]), y, side, kind)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left", pad=3)
        ax.set_xlim(-0.015, 0.62)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_ylim(-0.6, len(STRATA) - 0.4)
    for ax in axes[:, 0]:
        ax.set_yticks(ys, [f"{s[1]} ({post['strata'][s[0]]['n_coded']})" for s in STRATA])
    for ax in axes[1]:
        ax.set_xlabel("share of the frame")
    fig.legend(handles=stratum_legend(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09),
               fontsize=7.8, handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    save(fig, "quant_prevalence")


def fig_contrasts() -> None:
    post, post2 = load("posterior.json"), load("posterior_recoded.json")
    rows: list[tuple[str, str, str, str]] = [("P3|scrape", "P2|scrape", "T4", "T4: r/Palestine $-$ r/Israel")]
    media = []
    for name, body in post["contrasts"].items():
        a, b = name.split(" minus ")
        if b == "P2|media":
            media += [(float(body[t]["p_gt0"]), a, t) for t, _ in THEMES if float(body[t]["p_gt0"]) > 119 / 120]
    rows += [(a, "P2|media", t, f"{t}: {SHORT[a]} $-$ IL media") for _p, a, t in sorted(media, reverse=True)]
    rows.append(("P1|scrape", "P2|media", "T2", "T2: Gaza-side $-$ IL media"))
    others = [k for k, *_ in STRATA if k != "P2|open:gramgrin"]
    low = min(others, key=lambda b: float(post["contrasts"][f"P2|open:gramgrin minus {b}"]["T3"]["p_gt0"]))
    rows.append(("P2|open:gramgrin", low, "T3", f"T3: IL right TG $-$ {SHORT[low]}"))
    readings = (("p_gt0", "o", True, "frame share, Jeffreys prior"), ("p_gt0_uniform_prior", "o", False, "uniform prior"),
                ("p_gt0_if_one_positive_fewer_in_a", "<", False, "one positive fewer in the first stratum"),
                ("p_gt0_if_one_positive_more_in_b", ">", False, "one positive more in the second stratum"),
                ("recoded", "D", False, "second-round codes"))
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    levels = ((0.95, "0.95"), (79 / 80, "79/80"), (119 / 120, "119/120"), (239 / 240, "239/240"), (3599 / 3600, "3599/3600"))
    for j, (v, lab) in enumerate(levels):
        ax.axvline(logit(v), color=GRID, lw=0.9, zorder=0)
        ax.text(logit(v), len(rows) - 0.42 + 0.42 * (j % 2), lab, ha="center", va="bottom", fontsize=6.8, color=INK2)
    floor = 0.85
    for i, (a, b, t, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        r = post["contrasts"][f"{a} minus {b}"][t]
        vals = {"recoded": float(post2["contrasts"][f"{a} minus {b}"][t]["p_gt0"])}
        for key, _m, _f, _l in readings[:-1]:
            if r[key] is not None:
                vals[key] = float(r[key])
        xs = [logit(min(max(v, floor), 1 - 1e-6)) for v in vals.values()]
        ax.plot([min(xs), max(xs)], [y, y], color=NEUTRAL, lw=1.2, zorder=1, solid_capstyle="round")
        for key, mk, filled, _l in readings[::-1]:  # the frame-share reading is drawn last, on top
            if key in vals:
                ax.plot([logit(min(max(vals[key], floor), 1 - 1e-6))], [y], marker=mk, mec=INK, mew=1.0, ls="",
                        ms=4.4 if filled else (7.0 if mk == "D" else 5.6), mfc=INK if filled else "white",
                        zorder=4 if filled else 3)
    ax.set_yticks(range(len(rows)), [r[3] for r in rows][::-1])
    ticks = (0.9, 0.95, 0.99, 0.999, 0.9999)
    ax.set_xticks([logit(v) for v in ticks], [str(v) for v in ticks])
    ax.set_xlim(logit(floor), logit(0.99997))
    ax.set_ylim(-0.6, len(rows) + 0.45)
    ax.set_xlabel("posterior probability that the first stratum's frame share is the larger (logit scale)")
    ax.legend(handles=[Line2D([], [], ls="", marker=mk, ms=4.4 if filled else (7.0 if mk == "D" else 5.6), mec=INK,
                              mfc=INK if filled else "white", label=lab) for _k, mk, filled, lab in readings],
              loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=3, fontsize=7.4, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "quant_contrasts")


def fig_divergence() -> None:
    post, cov = load("posterior.json"), load("coverage_posterior.json")
    rows = []
    for name, p in post["pairs"].items():
        a, b = name.split(" vs ")
        rows.append((f"{SHORT[a]} vs {SHORT[b]}", float(p["sqrtD_at_design_weighted"]),
                     math.sqrt(float(p["D_projection_interval"][1])), a in MAIN and b in MAIN))
    rows.sort(key=lambda r: r[1])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 3.6), gridspec_kw={"width_ratios": [1.9, 1]})
    for y, (_lab, pt, hi, main) in enumerate(rows):
        c = INK if main else NEUTRAL
        ax.plot([0.0, hi], [y, y], color=c, lw=1.4, solid_capstyle="round", zorder=2)
        ax.plot([pt], [y], marker="o", ms=4.8, color=c, mfc=c if main else "white", mew=1.2, zorder=3, ls="")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.6)
    ax.set_xlim(0, max(r[2] for r in rows) * 1.04)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_xlabel(r"$\sqrt{D}$ (bits$^{1/2}$)")
    ax.set_title("Divergence: estimate and projection interval", fontsize=8.5, loc="left", color=INK)
    ax.legend(handles=[Line2D([], [], color=INK, marker="o", ms=4.8, lw=1.4, label="three scraped frames"),
                       Line2D([], [], color=NEUTRAL, marker="o", mfc="white", ms=4.8, lw=1.4, label="other pairs")],
              loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=7.4)
    null = next(r for r in cov["runs"] if r["scenario"] == "equal strata" and r["design"].startswith("pilot"))
    qs = null["odd_one_out"]["largest_vote_quantiles"]
    bx.axvspan(float(qs["q05"]), float(qs["q95"]), color=GRID, zorder=0, lw=0)
    bx.axvline(float(qs["q50"]), color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    votes = post["triples"][" / ".join(MAIN)]
    order = [s for s in STRATA if s[0] in MAIN][::-1]
    for y, (key, lab, _short, side, _kind) in enumerate(order):
        v = float(votes[key])
        bx.barh(y, v, height=0.5, color=SIDE[side], zorder=2)
        bx.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=8, color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})
    bx.set_yticks(range(3), [s[1].replace(" news channel", "") for s in order])
    bx.set_xlim(0, 1)
    bx.set_ylim(-0.6, 2.9)
    bx.set_xticks([0, 0.5, 1])
    bx.set_xlabel("share of posterior draws")
    bx.set_title("Odd one out", fontsize=8.5, loc="left", color=INK)
    bx.legend(handles=[Patch(color=GRID, label="largest share when the strata\nare equal: 5th to 95th percentile"),
                       Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="its median")],
              loc="upper center", bbox_to_anchor=(0.45, -0.24), fontsize=7.2, handlelength=1.4)
    fig.tight_layout(w_pad=1.4)
    save(fig, "quant_divergence")


def fig_reliability() -> None:
    agree, stab, cov = load("intercoder_agreement.json"), load("recode_stability.json"), load("coverage_posterior.json")
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1.05, 1.1, 1.15]})
    codes = ["T1", "T2", "T3", "T4", "T5", "T6", "stance"]
    for y, cd in enumerate(codes[::-1]):
        k1 = float(agree[cd]["kappa"])
        k2 = float(agree["design_weighted"]["all strata"][cd]["kappa"])
        k3 = float(stab[cd]["kappa"])
        ax.plot([min(k1, k2, k3), max(k1, k2, k3)], [y, y], color=GRID, lw=1.2, zorder=1)
        ax.plot([k1], [y], "o", ms=4.8, color=INK, zorder=3)
        ax.plot([k2], [y], "o", ms=4.8, mfc="white", mec=INK, mew=1.1, zorder=3)
        ax.plot([k3], [y], "D", ms=4.2, mfc="white", mec=INK2, mew=1.1, zorder=3)
    ax.axvline(0.8, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_yticks(range(len(codes)), codes[::-1])
    ax.set_xlim(0.4, 1.03)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"Cohen's $\kappa$")
    ax.set_title("Agreement and stability", fontsize=8.5, loc="left", color=INK)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.8, color=INK, label=f"two coders, n = {agree['n']}"),
                       Line2D([], [], ls="", marker="o", ms=4.8, mfc="white", mec=INK, label="same, design-weighted"),
                       Line2D([], [], ls="", marker="D", ms=4.2, mfc="white", mec=INK2, label=f"recoded, n = {stab['n']}")],
              loc="upper center", bbox_to_anchor=(0.4, -0.26), fontsize=7, handletextpad=0.2, labelspacing=0.3)

    runs = {(r["scenario"], "pilot" if r["design"].startswith("pilot") else "planned"): r for r in cov["runs"]}
    ts = [t for t, _ in THEMES]
    for (scen, design, col, filled, dx) in (("equal strata", "pilot", SIDE["G"], True, -0.2),
                                            ("equal strata", "planned", SIDE["I"], True, 0.0),
                                            ("boundary themes", "pilot", SIDE["G"], False, 0.2)):
        r = runs[(scen, design)]
        bx.plot([i + dx for i in range(len(ts))], [float(r["interval_coverage"][t]) for t in ts], "o", ms=4.8,
                mec=col, mew=1.2, mfc=col if filled else "white", ls="", zorder=3)
    bx.axhline(0.95, color=INK2, lw=0.8, ls=(0, (3, 2)))
    bx.set_xticks(range(len(ts)), ts)
    bx.set_ylim(0.84, 1.005)
    bx.set_ylabel("coverage of 95% intervals")
    bx.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    bx.set_title("Interval coverage", fontsize=8.5, loc="left", color=INK)
    bx.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.8, color=SIDE["G"], label="pilot design (30 + 30)"),
                       Line2D([], [], ls="", marker="o", ms=4.8, color=SIDE["I"], label="planned design (270 + 30)"),
                       Line2D([], [], ls="", marker="o", ms=4.8, mfc="white", mec=SIDE["G"], label="pilot, themes absent from a cell")],
              loc="upper center", bbox_to_anchor=(0.45, -0.26), fontsize=7, handletextpad=0.2, labelspacing=0.3)

    names = ["0.95", "0.975", "79/80", "119/120", "239/240"]
    for design, col in (("pilot", SIDE["G"]), ("planned", SIDE["I"])):
        r = runs[("equal strata", design)]
        one = [float(r["rule_rate_second_above_first"]["jeffreys"][n]["any_theme"]) for n in names]
        both = [float(r["rule_rate_either_direction_any_theme"][n]) for n in names]
        cx.plot(range(len(names)), one, "-o", ms=4.6, lw=1.3, color=col, zorder=3)
        cx.plot(range(len(names)), both, "-o", ms=4.6, lw=1.3, color=col, mfc="white", mew=1.2, zorder=3)
    cx.axhline(0.05, color=INK2, lw=0.8, ls=(0, (3, 2)))
    cx.set_xticks(range(len(names)), names, fontsize=6.6)
    cx.set_yscale("log")
    cx.set_yticks([0.01, 0.05, 0.2, 0.5], ["0.01", "0.05", "0.2", "0.5"])
    cx.set_ylim(0.006, 0.6)
    cx.set_xlabel("threshold on the posterior probability")
    cx.set_ylabel("share of replicates")
    cx.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    cx.set_title("A contrast declared, equal strata", fontsize=8.5, loc="left", color=INK)
    cx.legend(handles=[Line2D([], [], marker="o", ms=4.6, lw=1.3, color=INK2, label="one direction, any theme"),
                       Line2D([], [], marker="o", ms=4.6, lw=1.3, color=INK2, mfc="white", label="either direction, any theme")],
              loc="upper center", bbox_to_anchor=(0.45, -0.26), fontsize=7, handletextpad=0.3, labelspacing=0.3)
    fig.tight_layout(w_pad=1.0)
    save(fig, "quant_reliability")


if __name__ == "__main__":
    fig_prevalence()
    fig_contrasts()
    fig_divergence()
    fig_reliability()
    print("wrote figs/quant_prevalence, quant_contrasts, quant_divergence, quant_reliability (.pdf, .png)")
