#!/usr/bin/env python3
"""Quantitative figures from the committed aggregate results (quant/results/*.json).

Writes figs/quant_prevalence.pdf, figs/quant_divergence.pdf, figs/quant_reliability.pdf (+ .png).
Reads only aggregates; no raw text. Run from the paper directory: python3 quant/make_quant_figs.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIGS = HERE.parent / "figs"

# Reference categorical slots 1-3 (validated all-pairs, light mode); text stays in text inks.
SIDE = {"G": "#257de0", "I": "#f47230", "W": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#8a8a8a"

STRATA = [  # (key, label, side, scraped?)
    ("P1|scrape", "Gaza-side news channel (Telegram)", "G", True),
    ("P2|scrape", "r/Israel", "I", True),
    ("P2|open:gramgrin", "Israeli right-wing Telegram", "I", False),
    ("P3|scrape", "r/Palestine", "W", True),
    ("P3|open:wdj1995", "Western tweets (geotagged)", "W", False),
]
SHORT = {"P1|scrape": "Gaza-side", "P2|scrape": "r/Israel", "P2|open:gramgrin": "IL right TG",
         "P3|scrape": "r/Palestine", "P3|open:wdj1995": "W. tweets"}
THEMES = [("T1", "T1 material conditions"), ("T2", "T2 leadership accountability"),
          ("T3", "T3 armed-struggle valorization"), ("T4", "T4 collective delegitimization"),
          ("T5", "T5 ordinary life / coexistence"), ("T6", "T6 contest over standing")]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["FreeSerif", "DejaVu Serif"], "font.size": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0, "pdf.fonttype": 42,
    "axes.spines.top": False, "mathtext.fontset": "stix", "axes.spines.right": False, "legend.frameon": False,
})


def load(name: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((RES / name).read_text())
    return out


def save(fig: Figure, stem: str) -> None:
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def marker_kw(side: str, scraped: bool) -> dict:  # type: ignore[type-arg]
    c = SIDE[side]
    return {"marker": "o", "ms": 5.2, "mec": c, "mew": 1.3, "mfc": c if scraped else "white", "zorder": 3}


def legend_handles() -> list[Line2D]:
    h = [Line2D([], [], color=SIDE[s], lw=1.6, label=l) for s, l in
         (("G", "Gaza side"), ("I", "Israeli side"), ("W", "Western pro-Palestinian"))]
    h += [Line2D([], [], ls="", **{**marker_kw("G", True), "mfc": INK2, "mec": INK2}, label="scraped frame"),
          Line2D([], [], ls="", **{**marker_kw("G", False), "mec": INK2}, label="open benchmark")]
    return h


def fig_prevalence() -> None:
    jf = load("results_jeffreys.json")
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 3.9), sharey=True)
    ys = list(range(len(STRATA)))[::-1]
    for ax, (t, title) in zip(axes.flat, THEMES):
        for y, (key, _lab, side, scraped) in zip(ys, STRATA):
            est, lo, hi = jf[key][t]
            ax.plot([lo, hi], [y, y], color=SIDE[side], lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot([est], [y], **marker_kw(side, scraped))
        ax.set_title(title, fontsize=8.5, color=INK, loc="left", pad=3)
        ax.set_xlim(0, 0.62)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_ylim(-0.6, len(STRATA) - 0.4)
    for ax in axes[:, 0]:
        ax.set_yticks(ys, [s[1] for s in STRATA])
    for ax in axes[1]:
        ax.set_xlabel("prevalence (share of posts)")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06),
               fontsize=7.8, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    save(fig, "quant_prevalence")


def fig_divergence() -> None:
    d = load("results_direct.json")
    rows = []
    for name, p in d["pairs"].items():
        a, b = name.split(" vs ")
        lo, hi = p["D_projection_interval"]
        rows.append((f"{SHORT[a]} vs {SHORT[b]}", p["sqrtD"], math.sqrt(max(lo, 0.0)), math.sqrt(hi),
                     a in ("P1|scrape", "P2|scrape", "P3|scrape") and b in ("P1|scrape", "P2|scrape", "P3|scrape")))
    rows.sort(key=lambda r: r[1])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw={"width_ratios": [2.1, 1]})
    for y, (lab, pt, lo, hi, main) in enumerate(rows):
        c = INK if main else NEUTRAL
        ax.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot([pt], [y], marker="o", ms=5, color=c, mfc=c if main else "white", mew=1.2, zorder=3)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, max(r[3] for r in rows) * 1.04)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_xlabel(r"$\sqrt{D}$ (metric; bits$^{1/2}$)")
    ax.set_title("Pairwise divergence: point estimate and projection interval", fontsize=8.5, loc="left", color=INK)
    ax.legend(handles=[Line2D([], [], color=INK, marker="o", ms=5, lw=1.6, label="three scraped frames (G, I, W)"),
                       Line2D([], [], color=NEUTRAL, marker="o", mfc="white", ms=5, lw=1.6, label="involves a benchmark")],
              loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=7.5)
    odd = d["triples"]["P1|scrape / P2|scrape / P3|scrape"]
    labs = [("P1|scrape", "G  Gaza-side", "G"), ("P2|scrape", "I  r/Israel", "I"), ("P3|scrape", "W  r/Palestine", "W")]
    for y, (k, lab, s) in enumerate(labs[::-1]):
        v = odd[k]
        bx.barh(y, v, height=0.55, color=SIDE[s], zorder=2)
        bx.text(v + 0.02, y, f"{v:.0%}", va="center", fontsize=8, color=INK)
    bx.set_yticks(range(3), [l[1] for l in labs[::-1]])
    bx.set_xlim(0, 1)
    bx.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    bx.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    bx.set_title("Odd one out (share of bootstrap draws)", fontsize=8.5, loc="left", color=INK)
    fig.tight_layout(w_pad=1.5)
    save(fig, "quant_divergence")


def fig_reliability() -> None:
    k = load("intercoder_agreement.json")
    c50, c150 = load("coverage_n50.json"), load("coverage_n150.json")
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(6.4, 2.5), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    codes = ["T1", "T2", "T3", "T4", "T5", "T6", "stance"]
    for y, cd in enumerate(codes[::-1]):
        v = k[cd]["kappa"]
        ax.plot([0, v], [y, y], color=GRID, lw=1.2, zorder=1)
        ax.plot([v], [y], "o", ms=5, color=SIDE["G"], zorder=3)
        ax.text(v + 0.02, y, f"{v:.2f}", ha="left", va="center", fontsize=7.2, color=INK2)
    ax.axvline(0.8, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_yticks(range(len(codes)), codes[::-1])
    ax.set_xlim(0.5, 1.08)
    ax.set_xticks([0.6, 0.8, 1.0])
    ax.set_xlabel(r"Cohen's $\kappa$ (n = 260)")
    ax.set_title("Inter-coder agreement", fontsize=8.5, loc="left", color=INK)

    ts = [t for t, _ in THEMES]
    x = range(len(ts))
    for cov, lab, col, dx in ((c50, "50 items / stratum", SIDE["G"], -0.12), (c150, "150 items / stratum", SIDE["I"], 0.12)):
        bx.plot([i + dx for i in x], [cov["prevalence_coverage"][t] for t in ts], "o", ms=5, color=col, label=lab, zorder=3)
    bx.axhline(0.95, color=INK2, lw=0.8, ls=(0, (3, 2)))
    bx.text(5.45, 0.951, "nominal 0.95", fontsize=7, color=INK2, ha="right", va="bottom")
    bx.set_xticks(list(x), ts)
    bx.set_ylim(0.85, 1.0)
    bx.set_ylabel("coverage")
    bx.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    bx.set_title("Prevalence interval coverage", fontsize=8.5, loc="left", color=INK)
    bx.legend(loc="lower left", fontsize=7, handletextpad=0.2)

    pairs = ["01", "02", "12"]
    plab = {"01": "G–I", "02": "G–W", "12": "I–W"}
    for j, (cov, n, col) in enumerate(((c50, 50, SIDE["G"]), (c150, 150, SIDE["I"]))):
        for i, p in enumerate(pairs):
            perc, proj = cov["D_coverage_percentile_vs_projection"][p]
            xx = i + (-0.15 if j == 0 else 0.15)
            cx.plot([xx, xx], [perc, proj], color=col, lw=1.2, zorder=2)
            cx.plot([xx], [perc], "o", ms=5, mfc="white", mec=col, mew=1.2, zorder=3)
            cx.plot([xx], [proj], "o", ms=5, color=col, zorder=3)
    cx.axhline(0.95, color=INK2, lw=0.8, ls=(0, (3, 2)))
    cx.set_xticks(range(3), [plab[p] for p in pairs])
    cx.set_ylim(-0.05, 1.05)
    cx.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    cx.set_title(r"Coverage for $D$", fontsize=8.5, loc="left", color=INK)
    cx.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK2, label="percentile"),
                       Line2D([], [], ls="", marker="o", ms=5, color=INK2, label="projection")],
              loc="center right", fontsize=7, handletextpad=0.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "quant_reliability")


if __name__ == "__main__":
    fig_prevalence()
    fig_divergence()
    fig_reliability()
    print("wrote figs/quant_prevalence, quant_divergence, quant_reliability (.pdf, .png)")
