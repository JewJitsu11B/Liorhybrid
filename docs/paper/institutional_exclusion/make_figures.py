"""Figures for the institutional stag-hunt paper.

Every curve is computed from the functions in igames.py (the same formulas as the text), with
exact rationals converted to float only for plotting. Run: python3 make_figures.py
Writes fig_*.pdf next to this file.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction as Q
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import igames as g

OUT = Path(__file__).resolve().parent
R0, S0, T0, P0 = Q(5), Q(-2), Q(3), Q(2)

# Validated categorical slots 1-3 (dataviz reference palette, light mode); text stays in text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f1f1f1"
STYLES = ["-", "--", ":"]  # secondary encoding: identity never rests on colour alone

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.6, "legend.frameon": False, "savefig.bbox": "tight",
})


def _axes(ax: Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _save(fig: Figure, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_threshold() -> None:
    """q1(delta) for R -> R + v (Proposition 3.6(b),(c); Corollary 3.8)."""
    fig, ax = plt.subplots(figsize=(6.0, 2.5))
    _axes(ax)
    deltas = [Q(n, 20) for n in range(0, 101)]
    for v, col, ls in zip((0, 1, 2), (BLUE, ORANGE, AQUA), STYLES):
        R = R0 + v
        xs = [float(d) for d in deltas]
        ys = [float(g.threshold(R, S0, T0, P0, d)) for d in deltas]
        ax.plot(xs, ys, color=col, linestyle=ls)
        dstar = float(R - T0)
        ax.plot([dstar], [1.0], "o", color=col, markersize=4)
        ax.annotate(f"$v={v}$", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8)
    q2 = float(g.threshold(R0, S0, T0, P0, Q(0)))
    ax.axhline(q2, color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.annotate("$q_2$ ($v=0$)", (4.2, q2), xytext=(0, 3), textcoords="offset points", color=INK2, fontsize=8)
    ax.axhspan(1.0, 1.75, color=SHADE, zorder=0)
    ax.text(0.15, 1.6, r"$q_1(\delta)>1$: $\mathsf{D}$ strictly dominant for player 1",
            color=INK2, fontsize=8, va="center")
    ax.set_xlim(0, 5)
    ax.set_ylim(0.45, 1.75)
    ax.set_xlabel(r"burden $\delta$")
    ax.set_ylabel(r"required belief $q_1(\delta)$")
    _save(fig, "fig_threshold.pdf")


def fig_ruin() -> None:
    """Resource paths in the uniform-cost game, kappa = 4, W = 20 (Proposition 3.2)."""
    fig, ax = plt.subplots(figsize=(6.0, 2.3))
    _axes(ax)
    W, kappa = Q(20), Q(4)
    n_ruin = g.ruin_round(W, P0 - kappa)
    rounds = list(range(0, 15))
    cc = [float(W + n * (R0 - kappa)) for n in rounds]
    dd = [float(W + n * (P0 - kappa)) for n in rounds]
    ax.plot(rounds, cc, color=BLUE, linestyle="-", marker="o", markersize=3)
    ax.plot(rounds, dd, color=ORANGE, linestyle="--", marker="s", markersize=3)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(n_ruin, color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.annotate(f"ruin at round {n_ruin}", (n_ruin, 0), xytext=(5, 6), textcoords="offset points",
                color=INK, fontsize=8)
    ax.annotate(r"$(\mathsf{C},\mathsf{C})$ every round", (4, cc[4]), xytext=(0, 8),
                textcoords="offset points", ha="center", color=INK, fontsize=8)
    ax.annotate(r"$(\mathsf{D},\mathsf{D})$ every round", (4, dd[4]), xytext=(6, 6),
                textcoords="offset points", ha="left", color=INK, fontsize=8)
    ax.set_xlabel("round $n$")
    ax.set_ylabel("resource $W_i(n)$")
    _save(fig, "fig_ruin.pdf")


def fig_legibility() -> None:
    """E[x_t] = lambda^t x0 (Proposition 4.4) with exact enumeration of the chain."""
    fig, ax = plt.subplots(figsize=(6.0, 2.5))
    _axes(ax)
    eta, x0, tmax = Q(1, 5), Q(4, 5), 40
    for r, col, ls in zip((Q(9, 10), Q(3, 5), Q(3, 10)), (BLUE, ORANGE, AQUA), STYLES):
        lam = 1 - eta * (1 - r)
        ts = list(range(tmax + 1))
        ax.plot(ts, [float(lam ** t * x0) for t in ts], color=col, linestyle=ls)
        exact = [(t, float(g.legibility_expectation(x0, eta, r, t))) for t in range(0, 11)]
        ax.plot([t for t, _ in exact], [y for _, y in exact], "o", color=col, markersize=3.5,
                markerfacecolor="white", markeredgewidth=1.0)
        ax.annotate(f"$r={float(r):.1f}$", (tmax, float(lam ** tmax * x0)), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlim(0, tmax)
    ax.set_xlabel("interaction $t$")
    ax.set_ylabel(r"$\mathbb{E}[x_t]$ (log scale)")
    _save(fig, "fig_legibility.pdf")


def fig_masking() -> None:
    """The strip B in the (a, d) plane (Theorem 5.4), theta_G = 2, theta_D = 3/2."""
    tg, td, top = 2.0, 1.5, 6.0
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.set_aspect("equal")
    # strip -theta_D < a - d < theta_G inside the quadrant
    poly_a = [0, tg, top, top, top - td, 0]
    poly_d = [0, 0, top - tg, top, top, td]
    ax.fill(poly_a, poly_d, color=SHADE, zorder=0, linewidth=0)
    ax.plot([tg, top], [0, top - tg], color=BLUE, linestyle="-")
    ax.plot([0, top - td], [td, top], color=ORANGE, linestyle="--")
    ax.plot([0, top], [0, top], color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
    # twice-exceptional quadrant
    ax.add_patch(Rectangle((tg, td), top - tg, top - td, fill=False,
                                              hatch="////", edgecolor=AQUA, linewidth=0.0))
    ax.plot([tg, tg, top], [top, td, td], color=AQUA, linewidth=1.0)
    ax.text(4.6, 1.0, "ability\nservice", ha="center", color=INK, fontsize=8)
    ax.text(1.0, 4.6, "disability\nservice", ha="center", color=INK, fontsize=8)
    ax.text(3.75, 2.95, r"$\mathcal{B}$", color=INK, fontsize=11, ha="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.annotate(r"$a-d=\theta_G$", (top, top - tg), xytext=(2, -2), textcoords="offset points",
                color=INK, fontsize=8, va="top")
    ax.annotate(r"$a-d=-\theta_D$", (top - td, top), xytext=(0, 3), textcoords="offset points",
                color=INK, fontsize=8, ha="center")
    ax.annotate(r"$(a,a)$", (top, top), xytext=(2, 0), textcoords="offset points", color=INK2,
                fontsize=8, va="center")
    ax.set_xticks([0, tg, top])
    ax.set_xticklabels(["0", r"$\theta_G$", ""])
    ax.set_yticks([0, td, top])
    ax.set_yticklabels(["0", r"$\theta_D$", ""])
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("ability $a$")
    ax.set_ylabel("disability-related cost $d$")
    _save(fig, "fig_masking.pdf")


def _raster(ax: Axes, a1: Sequence[int], a2: Sequence[int], title: str,
            shade: tuple[int, int] | None = None) -> None:
    n = len(a1)
    if shade is not None:
        ax.axvspan(shade[0] - 0.5, shade[1] - 0.5, color=SHADE, zorder=0)
    for row, acts in ((1, a1), (0, a2)):
        for t, a in enumerate(acts, start=1):
            if a == 1:
                ax.add_patch(Rectangle((t - 0.45, row - 0.35), 0.9, 0.7,
                                                          color=BLUE, linewidth=0))
            else:
                ax.add_patch(Rectangle((t - 0.45, row - 0.35), 0.9, 0.7,
                                                          fill=False, edgecolor=INK2, linewidth=0.5))
    ax.set_xlim(0.3, n + 0.7)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["player 1", "player 2"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)


def fig_dynamics() -> None:
    """Example 6.5 and Theorem 6.6, computed by run_dynamics."""
    q = g.threshold(R0, S0, T0, P0, Q(0))
    fig, axs = plt.subplots(4, 1, figsize=(6.0, 4.4), sharex=True)
    rounds = 24
    a1, a2 = g.run_dynamics(1, [Q(1)], lambda t: q, q, [1], [1], rounds - 1,
                            false_report=lambda t: t == 2)
    _raster(axs[0], a1, a2, r"Example 6.5: $m=1$, $\delta=0$, false report in round 2")

    m, k, t0 = 3, 6, 4

    def acc(delta: Q) -> Callable[[int], Q]:
        q1 = g.threshold(R0, S0, T0, P0, delta)
        return lambda t: Q(-1) if t0 <= t < t0 + k else q1

    a1, a2 = g.run_dynamics(m, [Q(1)] * m, acc(Q(1)), q, [0] * m, [0] * m, rounds - m)
    _raster(axs[1], a1, a2, r"Theorem 6.6(a): $m=3$, $\delta=1\leq R-T$, accommodation in rounds 4--9",
            shade=(t0, t0 + k))
    a1, a2 = g.run_dynamics(m, [Q(1)] * m, acc(Q(3)), q, [0] * m, [0] * m, rounds - m)
    _raster(axs[2], a1, a2, r"Theorem 6.6(b): $m=3$, $\delta=3>R-T$, accommodation in rounds 4--9",
            shade=(t0, t0 + k))
    q1 = g.threshold(R0, S0, T0, P0, Q(1))
    a1, a2 = g.run_dynamics(m, [Q(1)] * m, lambda t: q1, q, [0] * m, [0] * m, rounds - m)
    _raster(axs[3], a1, a2, r"Theorem 6.6(c): $m=3$, $\delta=1$, no accommodation")
    axs[3].set_xlabel("round $t$")
    axs[3].set_xticks([1, 4, 8, 12, 16, 20, 24])
    fig.tight_layout(h_pad=0.6)
    _save(fig, "fig_dynamics.pdf")


def fig_residual() -> None:
    """Residual belief gap eps_t for K = {3, 4, 7} (Proposition 6.2)."""
    fig, ax = plt.subplots(figsize=(6.0, 2.5))
    _axes(ax)
    K = [3, 4, 7]
    ts = list(range(8, 81))
    rho = Q(3, 2)
    cases: list[tuple[str, Callable[[int], Q], str, str]] = [
        (r"$w_j=\rho^j$, $\rho=3/2$", lambda j: rho ** j, BLUE, "-"),
        (r"$w_j=1$", lambda j: Q(1), ORANGE, "--"),
        (r"$w_j=j$", lambda j: Q(j), AQUA, ":"),
    ]
    for label, w, col, ls in cases:
        ys = [float(g.residual(w, K, t)) for t in ts]
        ax.plot(ts, ys, color=col, linestyle=ls)
        ax.annotate(label, (ts[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=8)
    lim = float((rho - 1) * sum((rho ** (-u) for u in K), Q(0)))
    ax.axhline(lim, color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.annotate(r"limit $(\rho-1)\sum_{u\in K}\rho^{-u}$", (40, lim), xytext=(0, 5),
                textcoords="offset points", color=INK2, fontsize=8)
    ax.set_xlim(ts[0], ts[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel("round $t$")
    ax.set_ylabel(r"belief gap $\varepsilon_t$")
    _save(fig, "fig_residual.pdf")


def fig_collective() -> None:
    """Classes of Gamma_delta (Proposition 7.2) and equilibria of the contribution game (Theorem 7.5)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    # left: player 1's payoffs at (C,C) and (D,D), bands by class computed from the payoff tables
    deltas = [Q(n, 8) for n in range(-48, 65)]
    kinds = [g.classify_burden(R0, S0, T0, P0, d) for d in deltas]
    tint = {"dilemma": "#fde3d6", "coordination": SHADE}
    start = 0
    for i in range(1, len(deltas) + 1):
        if i == len(deltas) or kinds[i] != kinds[start]:
            if kinds[start] in tint:
                h = Q(1, 16)  # half a grid step: the class boundaries -(P-S), R-T, R-P are grid points
                ax1.axvspan(float(deltas[start] - h), float(deltas[i - 1] + h), color=tint[kinds[start]], zorder=0, lw=0)
            start = i
    xs = [float(d) for d in deltas]
    ax1.plot(xs, [float(R0 - d) for d in deltas], color=BLUE, linestyle="-")
    ax1.axhline(float(P0), color=ORANGE, linestyle="--")
    ax1.axhline(float(T0), color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax1.annotate(r"$u_1(\mathsf{C},\mathsf{C})=R-\delta$", (-2.6, float(R0) + 2.6), xytext=(6, 4),
                 textcoords="offset points", color=INK, fontsize=8)
    ax1.annotate(r"$u_1(\mathsf{D},\mathsf{D})=P$", (5.2, float(P0)), xytext=(0, -9),
                 textcoords="offset points", color=INK, fontsize=8)
    ax1.annotate(r"$T$", (7.6, float(T0)), xytext=(0, 2), textcoords="offset points", color=INK2, fontsize=8)
    for x0, y0, lab in ((-5.0, -3.3, "C dom."), (-1.0, -3.3, "coordination"), (2.5, 12.3, "dilemma"),
                        (5.5, -3.3, "exclusion")):
        ax1.text(x0, y0, lab, ha="center", fontsize=7.5, color=INK)
    ax1.set_xlim(-6, 8)
    ax1.set_ylim(-4, 13.2)
    ax1.set_xlabel(r"burden $\delta$")
    ax1.set_ylabel("payoff of player 1")
    # right: for each n, the burdens at which exclusion and accommodation are both equilibria
    ns = list(range(1, 11))
    lo, hi = [], []
    for n in ns:
        both = [d for d in (Q(k, 4) for k in range(9, 4 * 34)) if
                g.contribution_ne(R0, P0, d - (R0 - T0), [Q(0)] * n)
                and g.contribution_ne(R0, P0, d - (R0 - T0), [(d - (R0 - T0)) / n] * n)
                and R0 - (d - (R0 - T0)) / n > P0]
        lo.append(float(min(both)) if both else float("nan"))
        hi.append(float(max(both) + Q(1, 4)) if both else float("nan"))  # grid step 1/4; bound excluded
    edges = [n - 0.5 for n in ns] + [ns[-1] + 0.5]
    for n, a, b in zip(ns, lo, hi):
        if a == a:  # not nan
            ax2.fill_between([n - 0.4, n + 0.4], [a, a], [b, b], color="#fde3d6", lw=0)
            ax2.plot([n - 0.4, n + 0.4], [b, b], color=ORANGE, linestyle="--", lw=1.2)
    ax2.axhline(float(R0 - T0 + (R0 - P0)), color=BLUE, lw=1.2)
    ax2.axhline(float(R0 - T0), color=INK2, lw=0.8, linestyle=(0, (2, 2)))
    ax2.plot([3], [8], "o", color=INK, markersize=3.5)
    ax2.annotate("Ex. 7.6", (3, 8), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=7.5, color=INK)
    ax2.text(6.0, 3.5, "only accommodation", ha="center", fontsize=7.5, color=INK)
    ax2.text(7.3, 13.5, "both; exclusion\nPareto-dominated", ha="center", fontsize=7.5, color=INK)
    ax2.text(3.2, 24.0, "no Pareto-improving\naccommodation", ha="center", fontsize=7.5, color=INK)
    ax2.annotate(r"$\delta=R-T+N(R-P)$", (10.4, hi[-1]), xytext=(0, 3), textcoords="offset points",
                 ha="right", fontsize=7.5, color=INK)
    ax2.set_xlim(edges[0], edges[-1])
    ax2.set_ylim(1, 34)
    ax2.set_xticks(ns)
    ax2.set_xlabel("members $N$")
    ax2.set_ylabel(r"burden $\delta$")
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig_collective.pdf")


def main() -> None:
    fig_threshold()
    fig_ruin()
    fig_legibility()
    fig_masking()
    fig_dynamics()
    fig_residual()
    fig_collective()


if __name__ == "__main__":
    main()
