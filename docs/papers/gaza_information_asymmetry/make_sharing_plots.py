"""Figures for the sharing model (static PDF).  Every plotted value comes from the closed forms or the recurrences of
prop:sharing, prop:game and prop:dependence; no data are shown.  Usage: python3 make_sharing_plots.py [OUTDIR plain]"""
from __future__ import annotations

import sys
from fractions import Fraction as Fr

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"
PLAIN = len(sys.argv) > 2                      # the report: plain labels, no symbols
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK,
                     "axes.titlelocation": "left"})


def clean(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def leave_and_stay(ax: Axes) -> None:
    """Supply round by round for m(c) = m0 + m1 c with m0 >= a: testimony goes to 0, the false volume to m0."""
    a, m0, m1 = Fr(1), Fr(11, 10), Fr(1, 2)
    c, true, false = Fr(1), [], []
    for _ in range(21):
        true.append(float(a * c))
        false.append(float(m0 + m1 * c))
        c = a * c / (a * c + m0 + m1 * c)
    ax.plot(range(21), false, color=ORANGE, lw=2)
    ax.plot(range(21), true, color=BLUE, lw=2)
    ax.text(20, 1.19, "false clips", ha="right", color=INK)
    ax.text(20, 0.09, "genuine clips", ha="right", color=INK)
    clean(ax)
    ax.set(xlim=(0, 20), ylim=(0, 1.7), xlabel="round", ylabel="volume" if PLAIN else "volume (units of $a$)",
           title="Witnesses leave, sharing stays")
    ax.set_xticks([0, 5, 10, 15, 20])


def threshold(ax: Axes) -> None:
    """c(psi) = (a - (1 - psi) m0) / (a + m1 + psi m0), a = 1, m1 = 1/2."""
    xs = [Fr(k, 100) for k in range(151)]
    for psi, col, lab, at in ((Fr(0), BLUE, "reward\nignores truth", (0.05, 0.07)), (Fr(1, 2), AQUA, "half tied to truth", (0.70, 0.36))):
        ax.plot([float(x) for x in xs], [max(0.0, float((1 - (1 - psi) * x) / (1 + Fr(1, 2) + psi * x))) for x in xs], color=col, lw=2)
        ax.text(*at, lab, color=INK)
    ax.axvline(1, color=INK2, lw=0.8, ls=(0, (4, 3)))
    clean(ax)
    ax.set(xlim=(0, 1.5), ylim=(0, 0.75), ylabel="long-run trust" if PLAIN else "equilibrium credibility",
           xlabel="shared even if known to be false,\nbefore the change" if PLAIN else "$m_0$, unconditional volume\nbefore tying (units of $a$)",
           title="Tying the reward to truth")


def dilemma(ax: Axes) -> None:
    """Payoff of one sharer against the number of others who share unchecked: N = 20, W delta / a = 1/10, b = 1/2, W = 4, m = a/20."""
    n, own, b, base = 20, Fr(1, 10), Fr(1, 2), Fr(4) * (1 - Fr(1, 20))
    check = [float(base - own * k) for k in range(n)]
    share = [float(base - own * (k + 1) + b) for k in range(n)]
    ax.plot(range(n), share, color=ORANGE, lw=2)
    ax.plot(range(n), check, color=BLUE, lw=2)
    ax.plot([0], [check[0]], "o", color=BLUE, ms=7, mec="white", mew=1.2, zorder=5, clip_on=False)
    ax.plot([n - 1], [share[-1]], "o", color=ORANGE, ms=7, mec="white", mew=1.2, zorder=5, clip_on=False)
    ax.text(8.2, 3.55, "shares unchecked", color=INK)
    ax.text(1.0, 2.62, "checks first", color=INK)
    ax.annotate("all check", (0, check[0]), (1.5, 4.42), color=INK, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7})
    ax.annotate("nobody checks", (n - 1, share[-1]), (18.6, 1.62), ha="right", color=INK, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7})
    clean(ax)
    ax.set(xlim=(0, 19), ylim=(1.4, 4.7), xlabel="others who share unchecked", ylabel="payoff to one sharer",
           title="Best for each, worse for all")
    ax.set_xticks([0, 5, 10, 15, 19])


def pairing(axes: list[Axes]) -> None:
    """The same 20 glow values and the same 20 cost values, paired three ways by a cyclic shift."""
    n = 20
    vals = [(2 * i + 1) / (2 * n) for i in range(n)]
    for ax, j in zip(axes, (20, 10, 1)):
        cost = [vals[(i + j) % n] for i in range(n)]
        yes = [i for i in range(n) if vals[i] >= cost[i]]
        assert len(yes) == j
        no = [i for i in range(n) if i not in yes]
        ax.fill_between([0, 1], [0, 1], color="#f2f2f2", lw=0)
        ax.plot([vals[i] for i in yes], [cost[i] for i in yes], "o", color=ORANGE, ms=5, mec="white", mew=0.6)
        ax.plot([vals[i] for i in no], [cost[i] for i in no], "D", color=BLUE, ms=4.2, mec="white", mew=0.6)
        clean(ax)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=f"{100 * j // n}% share regardless", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.set_xlabel("good feeling" if PLAIN else r"felt reward $\varphi$")
    axes[0].set_ylabel("cost of sharing" if PLAIN else "cost $k$")


def selection(ax: Axes) -> None:
    """Share hostile among those with and without the need to matter: everyone, then sharers only."""
    q, s11, one, s00 = Fr(3, 10), Fr(9, 10), Fr(3, 5), Fr(1, 10)
    need, none = q * s11 / (q * s11 + (1 - q) * one), q * one / (q * one + (1 - q) * s00)
    for x, y, col in ((0, q, AQUA), (0.42, q, GREY), (1.2, need, AQUA), (1.62, none, GREY)):
        ax.bar(x, 100 * float(y), width=0.38, color=col)
        ax.text(x, 100 * float(y) + 2, f"{100 * float(y):.0f}%", ha="center", color=INK)
    clean(ax)
    ax.grid(False, axis="x")
    ax.set(ylim=(0, 100), xlim=(-0.35, 1.97), xticks=[0.21, 1.41], xticklabels=["everyone", "sharers only"],
           ylabel="share who are hostile", title="Selection makes a false link")
    ax.set_yticks([0, 25, 50, 75], ["0", "25%", "50%", "75%"])
    ax.bar(0, 0, color=AQUA, label="need to matter")
    ax.bar(0, 0, color=GREY, label="no such need")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5, handlelength=1, labelcolor=INK)


def main() -> None:
    fig, ax3 = plt.subplots(1, 3, figsize=(7.4, 2.55))
    leave_and_stay(ax3[0])
    threshold(ax3[1])
    dilemma(ax3[2])
    fig.tight_layout(w_pad=1.2)
    fig.savefig(f"{OUT}/model_sharing.pdf")
    plt.close(fig)
    fig, ax4 = plt.subplots(1, 4, figsize=(7.4, 2.35), width_ratios=[1, 1, 1, 1.45])
    pairing(list(ax4[:3]))
    selection(ax4[3])
    fig.tight_layout(w_pad=0.8)
    fig.savefig(f"{OUT}/model_dependence.pdf")
    plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
