#!/usr/bin/env python3
"""Figures for Part II, section 10 (the biquaternion kinematics behind the comparators).

  fig_bloch.png  same lean, different state: two closures with p(C) = 0.7, before and after a quarter turn
  fig_phase.png  left: the lean v_z against the relative phase of channels 0 and 3, for several decay weights;
                 right: the group commutator of two small rotations against the step size (Lie bracket, O(e^3) rest)
  fig_order.png  model H with no memory, stag hunt: two shocks in both orders, a commuting and a
                 non-commuting pair; the order difference appears, then the dynamics erase it
Run from the repository root:  python3 docs/explainer/make_kinematics_figs.py
"""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import cal_memory_games_carrier as m  # noqa: E402

BLUE, RED, TEAL, AMBER, GREY = "#1b6ca8", "#c8553d", "#2a9d8f", "#e9a23b", "#777777"
INK, MUTED = "#222222", "#555555"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold"})


def fig_bloch():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5))
    th = np.linspace(0, 2 * np.pi, 300)
    states = {"A": (np.array([0.0, 0.4]), BLUE), "B": (np.array([0.8, 0.4]), RED)}
    for ax, turn, title in [(axs[0], False, "Before: same lean, p(C) = 0.7"),
                            (axs[1], True, "After the same quarter turn")]:
        ax.plot(np.cos(th), np.sin(th), color="#bbbbbb", lw=1)
        ax.axhline(0, color="#dddddd", lw=0.8); ax.axvline(0, color="#dddddd", lw=0.8)
        for name, (v, col) in states.items():
            x, z = v
            if turn:                                   # rotation by 90 degrees about y: (x, z) -> (z, -x)
                x, z = v[1], -v[0]
            p = (1 + z) / 2
            pur = (1 + x * x + z * z) / 2
            ax.annotate("", xy=(x, z), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2, mutation_scale=12))
            ax.plot([x], [z], "o", color=col, ms=8, mec="white", mew=2)
            lab = f"{name}: p(C) = {p:.1f}\npurity {pur:.2f}"
            if not turn and name == "A":
                ax.text(-0.07, 0.33, lab, color=INK, fontsize=8.5, ha="right", va="top")
            elif not turn:
                ax.text(0.62, z + 0.08, lab, color=INK, fontsize=8.5, ha="right", va="bottom")
            elif name == "A":
                ax.text(x - 0.02, z + 0.08, lab, color=INK, fontsize=8.5, ha="right", va="bottom")
            else:
                ax.text(0.1, -0.45, lab, color=INK, fontsize=8.5, ha="right", va="center")
        if not turn:
            ax.axhline(0.4, color=GREY, lw=1, ls="--")
            ax.text(-0.82, -0.3, "dashed line (z = 0.4):\np(C) = 0.7 at every point", color=MUTED, fontsize=8, va="top")
        ax.text(0.03, 1.03, "cooperate (z = +1)", color=MUTED, fontsize=8)
        ax.text(0.03, -1.1, "defect (z = -1)", color=MUTED, fontsize=8)
        ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal")
        ax.set_xlabel("x (sideways, not measured)"); ax.set_ylabel("z (the measured lean)")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_bloch.png"), dpi=220)
    plt.close(fig)


def fig_phase():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ax = axs[0]
    phi = np.linspace(-np.pi, np.pi, 400)
    B = 0.5
    shades = ["#0b3d66", "#1b6ca8", "#5f9fd0", "#a8cbe8"]          # one hue, dark -> light as decay grows
    for a, col in zip([0.0, 0.25, 0.5, 1.5], shades):
        z0, z3 = a + B, a + B * np.exp(1j * phi)
        vz = 2 * np.imag(np.conj(z0) * z3) / (abs(z0) ** 2 + abs(z3) ** 2)
        ax.plot(phi, vz, color=col, lw=2, label=f"{a:g}")
    ax.legend(title="decay part (phase part 0.5)", fontsize=7.5, title_fontsize=7.5, frameon=False,
              loc="upper left", ncol=2)
    ax.axhline(0, color=GREY, lw=1, ls="--")
    ax.text(0.15, -0.1, r"real channels only: $v_z$ = 0", color=MUTED, fontsize=8, va="top")
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])
    ax.set_ylim(-1.05, 1.45)
    ax.set_xlabel("relative phase of channels 0 and 3")
    ax.set_ylabel(r"lean $v_z$,   p(C) = (1 + $v_z$)/2")
    ax.set_title("The lean is an angle, and decay dilutes it")

    ax = axs[1]
    I2 = np.eye(2)
    A, Bm = -0.5j * m.SZ, -0.5j * m.SX
    eps = np.logspace(-2.5, -0.3, 30)
    g1, g3 = [], []
    for e in eps:
        UA, UB = m.su2_exp(e * A), m.su2_exp(e * Bm)
        gc = UA @ UB @ UA.conj().T @ UB.conj().T
        g1.append(np.abs(gc - I2).max())
        g3.append(np.abs(gc - (I2 + e * e * (A @ Bm - Bm @ A))).max())
    ax.loglog(eps, g1, color=BLUE, lw=2)
    ax.loglog(eps, g3, color=RED, lw=2)
    ax.text(0.0035, 3e-2, "upper line: $U_A U_B U_A^{-1} U_B^{-1} - 1$\nslope 2, the Lie bracket", color=INK,
            fontsize=8, va="center")
    ax.text(0.05, 1.5e-7, "lower line: what is left\nafter $1 + \\varepsilon^2 [A,B]$\nslope 3", color=INK,
            fontsize=8, va="center")
    ax.set_xlabel(r"step size $\varepsilon$ of two small rotations")
    ax.set_ylabel("size of the difference")
    ax.set_title("Order matters at second order")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_phase.png"), dpi=220)
    plt.close(fig)


def fig_order():
    pairs = [("subsidy", "reframe", "push then turn (do not commute)"),
             ("subsidy", "rumor-", "push then push (commute)")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    t = np.arange(m.N + 1)
    for ax_i, (a, b, lab) in enumerate(pairs):
        ia, ib = m.PTYPES.index(a), m.PTYPES.index(b)
        c, shape = m.grid(order=[0, 1])
        c["k"] = np.full(2, 4); c["g"] = np.zeros(2, int); c["p0"] = np.full(2, 0.55)
        c["L"] = np.full(2, 16)
        c["pa"] = np.where(c["order"] == 0, ia, ib); c["pb"] = np.where(c["order"] == 0, ib, ia)
        c["t0a"] = np.full(2, 300); c["t0b"] = np.full(2, 316)
        P, *_ = m.run("H", c)
        d = np.abs(P[:, 0, 0] - P[:, 1, 0])
        axs[ax_i].semilogy(t, np.maximum(d, 1e-17), color=[RED, BLUE][ax_i], lw=2)
        axs[ax_i].axvspan(300, 332, color="#eeeeee", zorder=0)
        axs[ax_i].text(337, 1e-1, "shocks on\n(rounds 300-331)", color=MUTED, fontsize=8, va="center")
        axs[ax_i].set_xlim(280, 700); axs[ax_i].set_ylim(1e-17, 1)
        axs[ax_i].set_xlabel("round")
        axs[ax_i].set_title(lab)
        print(f"{lab}: max diff {d.max():.2e} at round {d.argmax()}, at 1000: {d[-1]:.1e}")
    axs[0].set_ylabel("order difference in p(C), player 1")
    axs[1].text(420, 1e-12, "exactly zero in either order\n(drawn at the floor)", color=INK, fontsize=8)
    axs[0].text(420, 1e-12, "peak 7 in 100 while the shocks are on,\nrounding level a few rounds after", color=INK, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_order.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig_bloch()
    fig_phase()
    fig_order()
