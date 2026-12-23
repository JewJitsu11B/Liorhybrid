"""Charts of the paper, from causal_core.py and replications.py. Exact rationals are converted to floats only for drawing."""

from __future__ import annotations

import math
from fractions import Fraction as Fr
from itertools import product
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import causal_core as cc
import legal as lg
import replications as rp

BLUE, RED, INK, SOFT, GRID = "#2E5E9E", "#B5452C", "#1F2328", "#5B626B", "#DDE1E6"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8.5, "text.color": INK, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "pdf.fonttype": 42})
B = (0, 1)
KAPPA = 1.959964  # two-sided 5 percent cutoff of the standard normal law, for drawing


def bare(ax: Any) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def stamp(fig: Any, text: str) -> None:
    """The kind of figure, printed on the image itself so that it stays with a copied picture."""
    fig.text(0.004, 0.012, text, fontsize=6.6, color=SOFT, ha="left", va="bottom")


def smoking() -> None:
    tables = [(50, 10, 1, 2, 10, 5, 2, 20), (14, 5, 16, 5, 10, 21, 10, 19), (30, 5, 20, 5, 5, 5, 25, 5)]
    titles = ["Law 1: smoking harms", "Law 2: almost no effect", "Law 3: the sign flips"]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.35), sharey=True)
    for ax, cells, title in zip(axes, tables, titles):
        law: cc.Law = {k: Fr(v, 100) for k, v in zip(product(B, repeat=3), cells)}
        rows = [[cc.conditional(law, {2: 1}, {0: x}) for x in B], [cc.frontdoor(law, x, 1) for x in B]]
        for y, (lo, hi) in zip((1, 0), rows):
            ax.plot([float(lo), float(hi)], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
            ax.scatter([float(lo)], [y], s=52, color=BLUE, zorder=3, edgecolor="white", linewidth=1.2, marker="o",
                       label="do not smoke" if y else None)
            ax.scatter([float(hi)], [y], s=52, color=RED, zorder=3, edgecolor="white", linewidth=1.2, marker="s",
                       label="smoke" if y else None)
            same = abs(float(hi - lo)) < 0.01
            for v, dy, c in ((lo, 0.17, INK), (hi, -0.33 if same or abs(float(hi - lo)) < 0.12 else 0.17, INK)):
                ax.text(float(v), y + dy, f"{v.numerator}/{v.denominator}", ha="center", fontsize=7, color=c)
        ax.set_title(title, fontsize=8.8, loc="left", color=INK)
        ax.set_xlim(0, 0.85)
        ax.set_ylim(-0.6, 1.5)
        ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", "1/4", "1/2", "3/4"])
        ax.set_yticks([1, 0], ["as observed", "after cutting\nthe wire"])
        ax.grid(axis="x", color=GRID, lw=0.7)
        bare(ax)
    axes[1].set_xlabel("probability of cancer")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower right", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.99, -0.02), handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=1.2)
    stamp(fig, "INVENTED NUMBERS, exact arithmetic")
    fig.savefig("figs/smoking.pdf")


def treatment() -> None:
    def bern(p: Fr, v: int) -> Fr:
        return p if v else 1 - p

    ks: list[cc.Mechanism] = [
        lambda _, v: Fr(1, 2), lambda _, v: Fr(1, 2),
        lambda w, v: bern(Fr(1 + 2 * w[1] + 4 * w[0], 8), v),
        lambda w, v: bern(Fr(1 + 2 * w[2], 4), v), lambda w, v: bern(Fr(1 + 2 * w[0], 4), v),
    ]
    seen = cc.marginal(cc.joint(ks, (2,) * 5), (1, 2, 3, 4))

    def c(a0: int, given: dict[int, int]) -> Fr:
        return cc.conditional(seen, {3: 1}, {0: a0, **given})

    rows = [
        ("no adjustment, second dose given", [c(a, {2: 1}) for a in B]),
        ("within the stratum $Z=0$", [c(a, {1: 0, 2: 1}) for a in B]),
        ("within the stratum $Z=1$", [c(a, {1: 1, 2: 1}) for a in B]),
        ("formula that carries the history", [cc.g_formula(seen, a, 1, 1) for a in B]),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 1.95))
    for i, (_, (v0, v1)) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([float(v0), float(v1)], [y, y], color=GRID, lw=3, zorder=1)
        ax.scatter([float(v0)], [y], s=56, color=BLUE, marker="o", zorder=3, edgecolor="white", linewidth=1.2,
                   label="first dose withheld" if i == 0 else None)
        ax.scatter([float(v1)], [y], s=24 if v0 == v1 else 56, color=RED, marker="s", zorder=4, edgecolor="white", linewidth=1.0,
                   label="first dose given" if i == 0 else None)
        if v0 == v1:
            ax.text(float(v0) + 0.012, y, f"both {v0}", va="center", fontsize=7.5)
        else:
            ax.text(float(v0) + 0.012, y, str(v0), va="center", fontsize=7.5)
            ax.text(float(v1) - 0.012, y, str(v1), va="center", ha="right", fontsize=7.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], color=INK)
    ax.set_xlim(0.25, 0.75)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xticks([0.25, 0.5, 0.75], ["1/4", "1/2", "3/4"])
    ax.set_xlabel("probability of recovery")
    ax.grid(axis="x", color=GRID, lw=0.7)
    bare(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 0.8), handletextpad=0.2)
    fig.tight_layout()
    stamp(fig, "INVENTED NUMBERS, exact arithmetic")
    fig.savefig("figs/treatment.pdf")


def gate() -> None:
    fig, ax = plt.subplots(figsize=(4.7, 2.2))
    rho = [Fr(k, 400) for k in range(1, 401)]
    for alpha, style, y in ((Fr(1, 20), "-", 0.60), (Fr(1, 100), "--", 0.24)):
        ax.plot([float(r) for r in rho], [float(cc.false_share(alpha, Fr(4, 5), r)) for r in rho], color=RED, lw=1.8, ls=style)
    ax.plot([0, 1], [0, 0], color=BLUE, lw=2.4)
    ax.text(0.085, 0.47, r"noisy gate, $\alpha=1/20$", fontsize=7.8)
    ax.annotate(r"noisy gate, $\alpha=1/100$", (0.025, float(cc.false_share(Fr(1, 100), Fr(4, 5), Fr(1, 40)))), (0.17, 0.27),
                fontsize=7.8, arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.7})
    ax.annotate("sound gate: always 0", (0.95, 0.0), (0.66, 0.2), fontsize=7.8, arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.7})
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "1/4", "1/2", "3/4", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "1/2", "1"])
    ax.set_xlabel(r"share $\rho$ of proposed claims that are true")
    ax.set_ylabel("false share of passes")
    ax.grid(color=GRID, lw=0.7)
    bare(ax)
    fig.tight_layout()
    stamp(fig, "EXACT CURVE, no data")
    fig.savefig("figs/gate.pdf")


def published() -> None:
    """Two published tables: Card and Krueger (1994), Table 3, rows 1-2, and Charig et al. (1986)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.55), width_ratios=(1.12, 1))
    pa, nj = (Fr(2333, 100), Fr(2117, 100)), (Fr(2044, 100), Fr(2103, 100))
    parallel = nj[0] + pa[1] - pa[0]
    left.plot([0, 1], [float(v) for v in pa], color=BLUE, lw=1.8, marker="o", ms=6, mec="white")
    left.plot([0, 1], [float(v) for v in nj], color=RED, lw=1.8, marker="s", ms=6, mec="white")
    left.plot([0, 1], [float(nj[0]), float(parallel)], color=RED, lw=1.2, ls="--")
    left.annotate("", (1.07, float(nj[1])), (1.07, float(parallel)), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.8})
    left.text(1.10, float(nj[1] + parallel) / 2, "11/4", va="center", fontsize=8.5)
    left.text(0.03, 23.5, "Pennsylvania", fontsize=8, color=INK)
    left.text(0.03, 21.0, "New Jersey", fontsize=8, color=INK)
    left.text(0.98, 18.0, "New Jersey, if it had\nmoved in parallel", fontsize=7.4, color=SOFT, ha="right", va="top")
    left.set_xlim(-0.08, 1.32)
    left.set_ylim(16.9, 24.2)
    left.set_xticks([0, 1], ["before", "after"])
    left.set_ylabel("mean employment per restaurant")
    left.set_title("Minimum wage, 1992", fontsize=8.8, loc="left", color=INK)
    counts = {"small stones": ((81, 87), (234, 270)), "large stones": ((192, 263), (55, 80)), "all patients": ((273, 350), (289, 350))}
    for y, (_, (a, b)) in zip((2, 1, 0), counts.items()):
        va, vb = Fr(*a), Fr(*b)
        right.plot([float(va), float(vb)], [y, y], color=GRID, lw=3, zorder=1)
        for v, n, c, m, name in ((va, a, RED, "s", "open surgery"), (vb, b, BLUE, "o", "keyhole")):
            right.scatter([float(v)], [y], s=46, color=c, marker=m, zorder=3, edgecolor="white", linewidth=1.1, label=name if y == 2 else None)
            side = "left" if v == max(va, vb) else "right"
            right.text(float(v) + (0.012 if side == "left" else -0.012), y, f"{n[0]}/{n[1]}", ha=side, va="center", fontsize=7.4)
    right.set_yticks([2, 1, 0], list(counts), color=INK)
    right.set_xlim(0.58, 1.04)
    right.set_ylim(-0.5, 3.0)
    right.set_xticks([0.6, 0.8, 1.0], ["3/5", "4/5", "1"])
    right.set_xlabel("share of successes")
    right.set_title("Kidney stones, 1986", fontsize=8.8, loc="left", color=INK)
    right.legend(frameon=False, fontsize=7.4, loc="upper right", ncol=2, bbox_to_anchor=(1.03, 1.03), handletextpad=0.1, columnspacing=0.8)
    for ax in (left, right):
        ax.grid(axis="y" if ax is left else "x", color=GRID, lw=0.7)
        bare(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=1.6)
    stamp(fig, "REAL DATA, published means and counts")
    fig.savefig("figs/published.pdf")


def sobel() -> None:
    """Null density of Sobel's statistic with both effects zero, N(0, 1/4), against the N(0, 1) it is compared with."""
    fig, ax = plt.subplots(figsize=(4.9, 2.2))
    xs = [k / 100 for k in range(-380, 381)]
    for sd, color, style in ((1.0, SOFT, "--"), (0.5, RED, "-")):
        ax.plot(xs, [math.exp(-0.5 * (x / sd) ** 2) / (sd * math.sqrt(2 * math.pi)) for x in xs], color=color, lw=1.8, ls=style)
    for cut in (-KAPPA, KAPPA):
        ax.axvline(cut, color=INK, lw=0.8, ls=":")
    ax.annotate("Sobel's statistic\nwhen neither path\nhas an effect", (-0.42, 0.56), (-2.12, 0.56), fontsize=7.8, color=INK, ha="right", va="center",
                arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.7})
    ax.annotate("the curve it is\ncompared with", (1.05, 0.23), (2.15, 0.36), fontsize=7.8, color=INK, va="center",
                arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.7})
    ax.text(2.04, 0.77, "reject", fontsize=7.4, color=SOFT)
    ax.text(-2.04, 0.77, "reject", fontsize=7.4, color=SOFT, ha="right")
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(0, 0.84)
    ax.set_yticks([0, 0.4, 0.8])
    ax.set_xlabel("value of the statistic")
    ax.set_ylabel("density")
    ax.grid(axis="y", color=GRID, lw=0.7)
    bare(ax)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    stamp(fig, "EXACT CURVE, no data")
    fig.savefig("figs/sobel.pdf")


def dots(ax: Any, y: float, left: Fr | float, right: Fr | float, labels: tuple[str, str], names: tuple[str, str] | None = None) -> None:
    """Two marks joined by a bar: a blue circle and a red square."""
    ax.plot([float(left), float(right)], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
    for v, c, m, k in ((left, BLUE, "o", 0), (right, RED, "s", 1)):
        ax.scatter([float(v)], [y], s=50, color=c, marker=m, zorder=3, edgecolor="white", linewidth=1.1, label=names[k] if names else None)
        ax.text(float(v), y + 0.19, labels[k], ha="center", fontsize=7.2)


def pain() -> None:
    """The front door on published counts: NHANES 1999-2004 with linked deaths."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 1.95), sharey=True)
    for ax, years in zip(axes, (3, 5)):
        for y, risk in zip((1, 0), rp.pain(years)):
            dots(ax, y, risk[0], risk[1], (f"{float(100 * risk[0]):.1f}", f"{float(100 * risk[1]):.1f}"),
                 ("no chronic pain", "chronic pain") if y == 1 else None)
        ax.set_title(f"dead within {years} years", fontsize=8.8, loc="left", color=INK)
        ax.set_xlim(0.03, 0.13)
        ax.set_ylim(-0.5, 1.55)
        ax.set_xticks([0.04, 0.08, 0.12], ["4", "8", "12"])
        ax.set_yticks([1, 0], ["as observed", "front-door formula\nthrough opioids"])
        ax.set_xlabel("percent")
        ax.grid(axis="x", color=GRID, lw=0.7)
        bare(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower right", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.99, -0.03), handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.4)
    stamp(fig, "REAL DATA, 13,887 adults")
    fig.savefig("figs/pain.pdf")


def mandate() -> None:
    """Gruber (1994), Table 3: the eight cell means of a triple difference, two rectangles side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.2))
    for ax, g, title in zip(axes, (1, 0), ("married women aged 20 to 40", "comparison group")):
        for state, c, m, name in ((0, BLUE, "o", "other states"), (1, RED, "s", "states with a mandate")):
            v = [Fr(rp.MANDATE[g, state, t]) for t in B]
            ax.plot([0, 1], [float(x) for x in v], color=c, lw=1.8, marker=m, ms=6, mec="white", label=name)
            for t in B:
                ax.text(t + (0.05 if t else -0.05), float(v[t]), rp.MANDATE[g, state, t], ha="left" if t else "right", va="center", fontsize=7.4)
        d = rp.corner_sum({k[1:]: v for k, v in rp.MANDATE.items() if k[0] == g})
        ax.set_title(f"{title}: {float(d):+.3f}".replace("-", "\N{MINUS SIGN}"), fontsize=8.8, loc="left", color=INK)
        ax.set_xlim(-0.32, 1.32)
        mid = {1: 1.455, 0: 1.69}[g]
        ax.set_ylim(mid - 0.125, mid + 0.125)
        ax.set_xticks([0, 1], ["before", "after"])
        ax.locator_params(axis="y", nbins=4)
        ax.grid(axis="y", color=GRID, lw=0.7)
        bare(ax)
    axes[0].set_ylabel("mean log hourly wage")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower right", ncol=2, frameon=False, fontsize=7.8, bbox_to_anchor=(0.99, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.6)
    stamp(fig, "REAL DATA, published means")
    fig.savefig("figs/mandate.pdf")


def nile() -> None:
    """A hidden level seen through noise: forecasts, and the weights of the past in them."""
    seen, hidden = rp.nile_variances()
    _, forecasts, gain = rp.nile_filter(seen, hidden)
    years, flow = [int(t) for t, _ in rp.DATA["nile"]], [float(v) for _, v in rp.DATA["nile"]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.2), width_ratios=(1.75, 1))
    left.scatter(years, flow, s=9, color=SOFT, zorder=2, linewidth=0)
    left.plot(years[1:], forecasts[1:-1], color=RED, lw=1.7, zorder=3)
    left.text(1882, 1360, "yearly flow", fontsize=7.8, color=INK, va="center")
    left.annotate("forecast from\nthe past alone", (1934, forecasts[1934 - 1871]), (1932, 540), fontsize=7.8, color=INK, va="center",
                  arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.7})
    left.set_ylabel("Nile at Aswan, $10^8$ m$^3$")
    left.set_xticks([1880, 1900, 1920, 1940, 1960])
    left.set_yticks([600, 900, 1200])
    left.grid(axis="y", color=GRID, lw=0.7)
    lags = range(1, 13)
    right.bar(list(lags), [gain * (1 - gain) ** (k - 1) for k in lags], color=RED, width=0.72)
    right.set_xticks([1, 4, 8, 12])
    right.set_yticks([0, 0.1, 0.2])
    right.set_xlabel("years back")
    right.set_ylabel("weight in the forecast")
    right.grid(axis="y", color=GRID, lw=0.7)
    bare(left)
    bare(right)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=1.6)
    stamp(fig, "REAL DATA, 100 yearly flows")
    fig.savefig("figs/nile.pdf")


def plow() -> None:
    """Acharya, Blackwell and Sen (2016), Table 1: printed estimate and interval, and the recomputed value."""
    printed = ((-6.00, 1.92), (-10.10, -2.30), (-13.21, -3.63))
    rows = ("total effect", "income held fixed,\nrest of the path ignored", "income held fixed,\nformula that carries the history")
    fig, ax = plt.subplots(figsize=(5.6, 1.95))
    for y, value, (low, high) in zip((2, 1, 0), rp.plow(), printed):
        ax.plot([low, high], [y, y], color=GRID, lw=4, zorder=1, solid_capstyle="round")
        ax.scatter([float(value)], [y], s=54, color=RED if y == 0 else BLUE, marker="s" if y == 0 else "o", zorder=3, edgecolor="white", linewidth=1.1)
        ax.text(float(value), y + 0.22, f"{float(value):.2f}".replace("-", "\N{MINUS SIGN}"), ha="center", fontsize=7.6)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks([2, 1, 0], rows, color=INK)
    ax.set_ylim(-0.45, 2.6)
    ax.set_xlabel("effect on women's share of political positions, percentage points")
    ax.grid(axis="x", color=GRID, lw=0.7)
    bare(ax)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    stamp(fig, "REAL DATA, 122 to 153 countries")
    fig.savefig("figs/plow.pdf")


def waterfall(ax: Any, rows: list[tuple[str, Fr, str]], total: str) -> None:
    """One bar for each route, starting where the bar above ends, and the printed total below."""
    start = Fr(0)
    for y, (_, strength, text) in zip(range(len(rows), 0, -1), rows):
        end = start + strength
        ax.barh(y, float(strength), left=float(start), height=0.62, color=BLUE)
        ax.plot([float(end)] * 2, [y - 1.31, y - 0.31], color=SOFT, lw=0.7)
        ax.text(float(end) + 0.003, y, text, fontsize=7.6, va="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        start = end
    ax.barh(0, float(total), height=0.62, color=RED)
    ax.text(float(total) + 0.003, 0, total, fontsize=7.6, va="center")
    ax.set_yticks(range(len(rows), -1, -1), [*(name for name, *_ in rows), "total, as printed"])
    ax.set_xlim(0, 0.32)
    ax.set_xticks([0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
    ax.grid(axis="x", color=GRID, lw=0.7)
    bare(ax)


def routes() -> None:
    """Two published total effects as sums over their routes."""
    fig, (sons, staff) = plt.subplots(2, 1, figsize=(6.0, 4.3))
    arrows, first = rp.ladder(), rp.LADDER[0]
    names: dict[tuple[str, ...], str] = {(): "direct", ("schooling",): "through schooling", ("occupation",): "through occupation",
                                         ("schooling", "occupation"): "through both"}
    found = rp.ladder_routes(first, "income", arrows)
    rows: list[tuple[str, Fr, str]] = []
    for way, name in names.items():
        stops = (first, *way, "income")
        steps = [f"{float(arrows[pair]):.4f}" for pair in zip(stops, stops[1:])]
        rows.append((name, found[way], " × ".join(steps) + (f" ≈ {float(found[way]):.4f}" if way else "")))
    waterfall(sons, rows, rp.PRINTED_LADDER_TOTALS["income"][0])
    sons.set_title("(a) from the father's occupation to the son's income", fontsize=8.8, loc="left", color=INK)
    sons.set_xlabel("standard deviations of income per standard deviation of the father's status")
    rows = [(name if name == "direct" else f"through {name}", strength,
             rp.PRINTED_DIRECT if name == "direct" else f"{rp.PRINTED_PATHS[name][0]} × {rp.PRINTED_PATHS[name][2]} ≈ {float(strength):.4f}")
            for name, strength in rp.routes().items()]
    waterfall(staff, rows, rp.PRINTED_TOTAL)
    staff.set_title("(b) from helpful colleagues to job satisfaction", fontsize=8.8, loc="left", color=INK)
    staff.set_xlabel("job satisfaction per unit of helpfulness")
    fig.tight_layout(rect=(0, 0.02, 1, 1), h_pad=1.4)
    stamp(fig, "REAL DATA, published coefficients")
    fig.savefig("figs/routes.pdf")


def paths() -> None:
    """Published path ratios against the two rejection regions: both separate tests, and Sobel's test."""
    fig, ax = plt.subplots(figsize=(4.9, 2.6))
    top_x, top_y = 7.4, 12.2
    ax.fill_between([KAPPA, top_x], KAPPA, top_y, color=GRID, lw=0, alpha=0.75)
    xs = [KAPPA + 0.002 * 1.012**k for k in range(1, 700) if KAPPA + 0.002 * 1.012**k < top_x]
    curve = [1 / math.sqrt(1 / KAPPA**2 - 1 / x**2) for x in xs]
    ax.fill_between(xs, [min(v, top_y) for v in curve], top_y, color=BLUE, lw=0, alpha=0.28)
    ax.plot(xs, curve, color=BLUE, lw=1.6)
    for name, dx, dy, side in (("politics", 0.15, 0.0, "left"), ("people", 0.15, 0.0, "left"), ("performance", -0.15, 0.0, "right"), ("achievement values", -0.15, 0.0, "right")):
        a, b = (abs(float(v)) for v in rp.ratios(name))
        ax.scatter([a], [b], s=46, color=RED, marker="s", edgecolor="white", linewidth=1.1, zorder=4)
        ax.text(a + dx, b + dy, f"{name}, $|S|={abs(rp.sobel(name)):.2f}$", fontsize=7.6, ha=side, va="center", zorder=5)
    ax.text(2.9, 7.3, "Sobel's test rejects", fontsize=7.8, color=INK)
    ax.annotate("only the two\nseparate tests do", (2.08, 4.6), (0.12, 6.0), fontsize=7.8, color=INK, va="center",
                arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.7})
    ax.set_xlim(0, top_x)
    ax.set_ylim(0, top_y)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_yticks([0, 4, 8, 12])
    ax.set_xlabel(r"first path: $|\hat a|/s$")
    ax.set_ylabel(r"second path: $|\hat b|/r$")
    bare(ax)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    stamp(fig, "REAL DATA, published coefficients")
    fig.savefig("figs/paths.pdf")


def designs() -> None:
    """The three designs of the toy sketch on published data: a jump, a kink with its policy, an interrupted series."""
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.3))
    (vote, grants), (ban, staff) = axes

    def poly(c: rp.Fit, x: float) -> float:
        return sum(float(c[f"x{k}"]) * x**k for k in range(5))

    left, right = rp.house()
    bins = rp.DATA["house"]["bins"]
    vote.scatter([(b + 0.5) / 100 for b, _, _ in bins], [float(Fr(s) / n) for _, n, s in bins], s=9, color=SOFT, linewidth=0, zorder=2)
    for c, grid in ((left, [-k / 100 for k in range(25, -1, -1)]), (right, [k / 100 for k in range(26)])):
        vote.plot(grid, [poly(c, x) for x in grid], color=BLUE, lw=1.9, zorder=3)
    vote.axvline(0, color=INK, lw=0.7, ls=":")
    vote.annotate("", (0.012, float(right["x0"])), (0.012, float(left["x0"])), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.8})
    vote.text(0.022, float(left["x0"] + right["x0"]) / 2 - 0.012, f"jump {float(rp.house_jump()):.3f}", fontsize=7.8, va="center")
    vote.set_xlabel("Democratic margin in one election")
    vote.set_ylabel("vote share in the next")
    vote.set_xticks([-0.2, 0, 0.2])
    vote.set_yticks([0.4, 0.5, 0.6])
    vote.set_title("(a) threshold: US House", fontsize=8.8, loc="left", color=INK)

    ratio, _, coefs = rp.sicily_step()
    rows = [[float(v) for v in r] for r in rp.DATA["sicily"]]
    months = [r[0] + (r[1] - 0.5) / 12 for r in rows]
    ban.scatter(months, [1e5 * r[2] / r[5] for r in rows], s=9, color=SOFT, linewidth=0, zorder=2)
    for on, style, color, part in ((0, "-", BLUE, months[:36]), (1, "-", BLUE, months[36:]), (0, "--", RED, months[36:])):
        ban.plot(part, [1e5 * math.exp(coefs[0] + coefs[1] * on + coefs[2] * ((t - 2002) * 12 + 0.5)) for t in part], color=color, lw=1.9 if style == "-" else 1.3, ls=style, zorder=3)
    ban.axvline(2005, color=INK, lw=0.7, ls=":")
    ban.text(2005.08, 178, f"rate ratio {ratio:.3f}", fontsize=7.8)
    ban.set_xlabel("smoking ban in January 2005")
    ban.set_ylabel("coronary admissions per\n100,000 person-years")
    ban.set_xticks([2002, 2003, 2004, 2005, 2006])
    ban.set_yticks([180, 220, 260])
    ban.set_title("(c) interrupted series: Sicily", fontsize=8.8, loc="left", color=INK)

    for ax, name, column, title in ((grants, "grants", 2, "(b) kink, policy: grants in Sweden"), (staff, "admin", 3, "(b) kink, outcome: local staff")):
        c, scale = rp.kink(name, "10", 1), 100 if name == "grants" else 1
        ax.scatter([b[0] + 0.5 for b in rp.DATA["kink"]["bins"]], [scale * float(Fr(b[column]) / b[1]) for b in rp.DATA["kink"]["bins"]], s=14, color=SOFT, linewidth=0, zorder=2)
        t = rp.DATA["kink"]["10"]
        weight = {n: Fr(t["gram"][i][i]) for i, n in enumerate(t["names"]) if n in c and n.startswith("year")}
        level = float(sum((c[n] * w for n, w in weight.items()), Fr(0)) / t["n"])
        slope, bend = float(c["m1"]), float(c["ramp"])
        ax.plot([-10, 0, 10], [scale * (level - 10 * slope), scale * level, scale * (level + 10 * (slope + bend))], color=BLUE, lw=1.9, zorder=3)
        ax.plot([0, 10], [scale * level, scale * (level + 10 * slope)], color=RED, lw=1.3, ls="--", zorder=3)
        ax.axvline(0, color=INK, lw=0.7, ls=":")
        ax.set_xlabel("net out-migration beyond 2 percent")
        ax.set_title(title, fontsize=8.8, loc="left", color=INK)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.locator_params(axis="y", nbins=4)
    grants.set_ylabel("grants, SEK per head")
    staff.set_ylabel("administrative staff\nper 1,000 inhabitants")
    staff.text(-9.8, 6.75, f"ratio of kinks:\n{float(rp.kink_ratio('10', 1)):.3f} per 100 SEK", fontsize=7.8, va="center")
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=0.7)
        bare(ax)
    fig.tight_layout(rect=(0, 0.025, 1, 1), w_pad=1.4, h_pad=1.2)
    stamp(fig, "REAL DATA: 6,558 races; 59 months; 2,047 municipality-years")
    fig.savefig("figs/designs.pdf")


def markets() -> None:
    """Dreber et al. (2015): 43 published findings on the curves of the noisy gate."""
    fig, ax = plt.subplots(figsize=(4.7, 2.5))
    rho = [Fr(k, 400) for k in range(1, 401)]
    for power, y in ((Fr(1, 2), 0.60), (Fr(99, 100), 0.24)):
        ax.plot([float(r) for r in rho], [float(cc.false_share(Fr(1, 20), power, r)) for r in rho], color=GRID, lw=1.6, zorder=1)
    for state, c, m, name in (("Yes", BLUE, "o", "replicated"), ("No", RED, "s", "did not replicate"), ("", SOFT, "D", "no replication result")):
        s = [x for x in rp.markets() if (x["replicated"] == state if state else x["replicated"] not in ("Yes", "No"))]
        if s:
            ax.scatter([float(x["before"]) for x in s], [float(x["false share"]) for x in s], s=26, color=c, marker=m, edgecolor="white", linewidth=0.8, zorder=3, label=name)
    ax.set_xlim(0, 0.75)
    ax.set_ylim(-0.02, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", "1/4", "1/2", "3/4"])
    ax.set_yticks([0, 0.5, 1], ["0", "1/2", "1"])
    ax.set_xlabel(r"chance $\rho$ that the claim was true before the study")
    ax.set_ylabel("chance that it is false\nafter passing")
    ax.grid(color=GRID, lw=0.5)
    bare(ax)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right", handletextpad=0.1)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    stamp(fig, "REAL DATA, 43 psychology findings, market beliefs")
    fig.savefig("figs/markets.pdf")


def two_risks() -> None:
    half = Fr(1, 2)
    fig, ax = plt.subplots(figsize=(2.85, 3.0))
    ax.fill([0, 0, 0.5], [0, 1, 1], color=BLUE, alpha=0.16, lw=0)
    ax.fill([0.5, 1, 1], [1, 0, 1], color=RED, alpha=0.14, lw=0)
    ax.plot([0, 0.5], [0, 1], color=BLUE, lw=1.8)
    ax.plot([0.5, 1], [1, 0], color=RED, lw=1.8)
    ax.plot([0, 1], [0, 1], color=SOFT, lw=0.9, ls=(0, (4, 3)))
    for x, y, word in ((0.17, 0.74, "shown"), (0.85, 0.6, "refuted"), (0.56, 0.25, "open")):
        assert lg.verdict(Fr(str(y)), Fr(str(x)), half) == word
        ax.text(x, y, word, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(0.31, 0.345, "equal risks", fontsize=7.2, color=SOFT, ha="center", va="center", rotation=45)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1], ["0", "1/2", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "1/2", "1"])
    ax.set_xlabel(r"risk with what was due, $p_{\mathrm{due}}$")
    ax.set_ylabel(r"risk with what was done, $p_{\mathrm{done}}$")
    bare(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    stamp(fig, "EXACT REGIONS, no data")
    fig.savefig("figs/two_risks.pdf")


def in_court() -> None:
    ratio = {k: [Fr(v) for v in vs] for k, vs in rp.PRINTED_RISK_RATIOS.items()}
    rows: list[tuple[str, list[Fr], list[Fr]]] = [  # name, least shares, least shares at the ends of the printed interval
        ("vaccine, paralysis\nwithin 6 weeks", [Fr(rp.MICHIGAN[0]) / Fr(rp.MICHIGAN[1])], []),
        ("vaccine, 11 to 16 weeks\n(Manko)", [Fr(rp.MANKO[0]) / Fr(rp.MANKO[1])], []),
        ("vaccine, 13 to 18 weeks,\nseven baselines (Cook)", [Fr(rp.COOK_DONE) / Fr(v) for v in rp.COOK_DUE.values()], []),
        ("fallout, child leukemia\n(Allen)", ratio["fallout"][:1], ratio["fallout"][1:]),
        ("Vioxx against naproxen,\nclots (Garza)", ratio["naproxen"][:1], ratio["naproxen"][1:]),
        ("the same trial,\nheart attacks (Garza)", ratio["heart attacks"], []),
        ("Vioxx against placebo,\nclots (Garza)", ratio["placebo"][:1], ratio["placebo"][1:]),
        ("asbestos, colon cancer\n(Landrigan)", ratio["asbestos"][:1], []),
    ]
    fig, ax = plt.subplots(figsize=(3.6, 3.25))
    for y, (_, ratios, ends) in zip(range(len(rows) - 1, -1, -1), rows):
        least = [float(rp.least_share(r)) for r in ratios]
        ax.plot([min(least), 1], [y, y], color=BLUE, lw=5, alpha=0.22, solid_capstyle="butt", zorder=1)
        if ends:
            lo, hi = (float(rp.least_share(r)) for r in ends)
            ax.plot([lo, hi], [y, y], color=INK, lw=0.9, zorder=2)
        ax.scatter(least, [y] * len(least), s=26 if len(least) == 1 else 15, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    ax.axvline(0.5, color=RED, lw=1.2, zorder=0)
    ax.set_yticks(range(len(rows) - 1, -1, -1), [name for name, _, _ in rows], fontsize=7.4)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "1/4", "1/2", "3/4", "1"])
    ax.set_xlabel("share of the harmed who would\notherwise have been spared", fontsize=8.2)
    ax.grid(axis="x", color=GRID, lw=0.7)
    bare(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    stamp(fig, "REAL DATA, printed rates and risk ratios")
    fig.savefig("figs/in_court.pdf")


def split() -> None:
    """Two groups of the harmed as columns: the width is the share of the harmed, the height the share of but-for cases."""
    parts = [(Fr(1, 10), Fr(1, 10)), (Fr(5, 10), Fr(1, 10))]  # risks with and without the conduct in the two halves
    harmed = [p1 / 2 for p1, _ in parts]
    widths, heights = [h / sum(harmed) for h in harmed], [rp.least_share(p1 / p0) for p1, p0 in parts]
    assert (widths, heights) == ([Fr(1, 6), Fr(5, 6)], [Fr(0), Fr(4, 5)])
    whole = sum((w * h for w, h in zip(widths, heights)), Fr(0))
    fig, ax = plt.subplots(figsize=(2.85, 2.75))
    left = Fr(0)
    for w, h, color in zip(widths, heights, (SOFT, BLUE)):
        ax.bar(float(left), float(h), width=float(w), align="edge", color=color, alpha=0.3, edgecolor="white", linewidth=1.5)
        ax.plot([float(left) + 0.008, float(left + w) - 0.008], [float(h)] * 2, color=color, lw=2.2, solid_capstyle="butt", zorder=3)
        ax.text(float(left + w / 2), float(h) + 0.025, "4/5" if h else "0", ha="center", fontsize=8.5)
        left += w
    ax.plot([0, 1], [float(whole)] * 2, color=INK, lw=1.3, ls=(0, (4, 2)), zorder=2)
    ax.text(0.985, float(whole) - 0.02, "all of them: 2/3", ha="right", va="top", fontsize=8)
    ax.axhline(0.5, color=RED, lw=1.2, zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([float(widths[0] / 2), float(widths[0] + widths[1] / 2)], ["immune half\n1/6", "sensitive half\n5/6"], fontsize=8)
    ax.set_yticks([0, 0.5, 1], ["0", "1/2", "1"])
    ax.set_xlabel("the harmed, by the half they come from")
    ax.set_ylabel("share who would have been spared")
    bare(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    stamp(fig, "INVENTED NUMBERS, exact arithmetic")
    fig.savefig("figs/split.pdf")


def weeks() -> None:
    fig, ax = plt.subplots(figsize=(3.6, 2.75))
    ax.axhline(50, color=RED, lw=1.2, zorder=1)
    for k, ((a, b), ratio) in enumerate(rp.WEEKS_PLAINTIFF.items()):
        share = 100 * float(rp.least_share(Fr(ratio)))
        ax.plot([a - 0.42, b + 0.42], [share, share], color=INK, lw=1.7, solid_capstyle="butt", zorder=2,
                label="expert for a plaintiff (Varga)" if k == 0 else None)
    for week, (lo, hi) in rp.WEEKS_STUDY.items():
        if lo != hi:
            ax.plot([week, week], [float(lo), float(hi)], color=BLUE, lw=4.2, solid_capstyle="round", zorder=3)
        else:
            ax.scatter([week], [float(lo)], s=26, color=BLUE, edgecolor="white", linewidth=0.7, zorder=4, clip_on=False,
                       label="author of the national study (Migliorini)" if week == 1 else None)
    ax.set_xlim(0.4, 16.6)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 4, 8, 10, 12, 16])
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("weeks from the vaccination to the disease")
    ax.set_ylabel("chance that the vaccine did it")
    ax.grid(axis="y", color=GRID, lw=0.7)
    bare(ax)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="upper left", ncol=1, frameon=False, fontsize=7.4, bbox_to_anchor=(0.12, 1.01), handletextpad=0.4,
               labelspacing=0.25)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    stamp(fig, "REAL DATA, testimony printed in two opinions")
    fig.savefig("figs/weeks.pdf")


def claim() -> None:
    n, qs = 5, [Fr(k, 200) for k in range(80, 201)]
    x = [float(q) for q in qs]
    low, high = ([float(lg.claim_range([q] * n)[end]) for q in qs] for end in (0, 1))
    fig, ax = plt.subplots(figsize=(2.85, 2.75))
    ax.fill_between(x, low, high, color=BLUE, alpha=0.13, lw=0)
    ax.plot(x, high, color=BLUE, lw=1.8)
    ax.plot(x, low, color=RED, lw=1.8)
    ax.plot(x, [float(q**n) for q in qs], color=INK, lw=1.3, ls=(0, (4, 2)))
    ax.axhline(0.5, color=SOFT, lw=0.9)
    need = lg.enough_each(n, Fr(1, 2))
    ax.scatter([float(need)], [0.5], s=26, color=RED, edgecolor="white", linewidth=0.8, zorder=3)
    ax.text(float(need) + 0.012, 0.44, "9/10", fontsize=8)
    ax.text(0.655, 0.725, "at most", fontsize=7.8, rotation=36, ha="center", va="center")
    ax.text(0.665, 0.2, "if independent", fontsize=7.8, rotation=36, ha="center", va="center")
    ax.text(0.905, 0.2, "at least", fontsize=7.8, rotation=71, ha="center", va="center")
    ax.set_xlim(0.4, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], ["0.4", "1/2", "0.6", "0.7", "0.8", "0.9", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "1/2", "1"])
    ax.set_xlabel("probability of each of five elements")
    ax.set_ylabel("probability of the whole claim")
    bare(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    stamp(fig, "EXACT CURVES, no data")
    fig.savefig("figs/claim.pdf")


def judges() -> None:
    fig, ax = plt.subplots(figsize=(3.6, 2.75))
    names = ["preponderance of\nthe evidence", "clear and\nconvincing", "clear, unequivocal\nand convincing", "beyond a\nreasonable doubt"]
    for y0, answers in zip((3, 2, 1, 0), rp.JUDGES.values()):
        seen: dict[int, int] = {}
        for lo, hi in sorted((float(a[0]), float(a[1])) for a in answers if a):
            place = round((lo + hi) / 2)  # answers less than half a point apart are stacked, so that no dot hides another
            k = seen.get(place, 0)
            seen[place] = k + 1
            y = y0 + 0.115 * ((k + 1) // 2) * (-1 if k % 2 else 1)
            if hi > lo:
                ax.plot([lo, hi], [y, y], color=BLUE, lw=1.7, solid_capstyle="round", zorder=2)
            else:
                ax.scatter([lo], [y], s=19, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_yticks([3, 2, 1, 0], names, fontsize=7.8)
    ax.set_xlim(46, 101)
    ax.set_ylim(-0.6, 3.6)
    ax.set_xticks([50, 60, 70, 80, 90, 100], ["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.set_xlabel("probability that the standard requires")
    ax.grid(axis="x", color=GRID, lw=0.7)
    bare(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    stamp(fig, "REAL DATA, ten federal judges, 1978")
    fig.savefig("figs/judges.pdf")


smoking()
treatment()
gate()
published()
sobel()
pain()
mandate()
nile()
plow()
routes()
paths()
designs()
markets()
two_risks()
in_court()
split()
weeks()
claim()
judges()
