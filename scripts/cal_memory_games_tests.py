#!/usr/bin/env python3
"""Tests of the CAL memory games (scripts/cal_memory_games.py), long runs, with perturbations.

Same four games from "Rigorous Curiosity", same law, alpha in {0, 0.5, 1.5, 2} plus a memoryless
reference (ref, T = J), every condition advanced in parallel in one batch.

  T = alpha J - (1 - alpha) sum_j w_j J(t - j),   w_j = ((j+1)^alpha - j^alpha)/Gamma(alpha+1)

Three readouts of the same law (what the observer acts on):
  lin    J = expected payoff u (real);  p_C = sigmoid(beta (T_C - T_D)),  beta = 1.
         This is the first run's readout.  A constant payoff gap is felt with flipped sign below alpha = 1.
  bornE  The poster's source current with A = 1:  J_a = exp(-H_a / tau_E),  H_a = -u_a.
         Born readout p_C = |T_C|^2 / (|T_C|^2 + |T_D|^2).  Memoryless, this IS the logit with
         beta = 2 / tau_E; tau_E = 2 matches lin.  A common factor of the history cancels in the ratio.
  bornEP The poster's current with A = B = 1/2:  J_a = (1/2) exp(u_a/tau_E) + (1/2) exp(i S_a/hbar),
         S_a = sum of u_a over rounds played (the action), hbar = 2 (max 3 rad per round).
  Modelling choices not in the PDF: H = -u, S = accumulated u, tau_E = 2, hbar = 2.

Observer feedback (the post: costs alter the observer, who discards information to conserve
resources): depletion d = max(0, (R0 - R)/R0); the belief about the opponent is updated at rate
eta = 1/(1 + kappa d):  qhat <- qhat + eta (q_seen - qhat).  kappa = 0 is the first run.

Perturbations on player 1 only, window [t0, t0 + L):
  rumor-  P1 is told P2 defects:     q_seen = 0       (bad)
  rumor+  P1 is told P2 cooperates:  q_seen = 1       (good)
  cost    cooperating costs P1 an extra 4 (the post's cost), real payoff and resources   (bad)
  subsidy cooperating pays P1 an extra 4                                                  (good)
Each perturbed run has an unperturbed twin; the effect is read against the twin at the end
(hysteresis = the system does not come back after the perturbation is removed).

Sections
  1  Readouts: end states of the four games, 1000 rounds, starts p0 = 0..1.  Does the sub-1
     "cooperation" of the lin readout survive the Born readout?
  2  Observer feedback kappa = 0, 2, 8: end states and exhaustion.
  3  Perturbations, good and bad, short to long, from a cooperative start (p0 = 0.95) and a
     defecting one (p0 = 0.05): end state flipped?  |p - p_twin| at the end, and its decay.
Writes media/cal_memory_games_tests.png when matplotlib is present.

Usage:  python3 scripts/cal_memory_games_tests.py [--beta B] [--tau TAU_E] [figure.png]
        defaults beta = 1, tau_E = 2 (the same noise level for both readouts)
"""
import math
import os
import sys
import time

import numpy as np
from jaxtyping import Complex, Float, Inexact, Int

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cal_memory_games import ALPHAS, GAMES, GNAMES, cal_memory, kernel_weights  # noqa: E402

LABELS = ["a=0", "a=0.5", "a=1.5", "a=2", "ref"]
READOUTS = ["lin", "bornE", "bornEP"]
N = 1000
BETA, TAU_E, HBAR, R0 = 1.0, 2.0, 2.0, 20.0
A = np.array([GAMES[g] for g in GNAMES], dtype=float)
PTYPES = ["none", "rumor-", "rumor+", "cost", "subsidy"]


def born_readout(T: Complex[np.ndarray, "batch 2 2"]) -> Float[np.ndarray, "batch 2"]:
    """p_C = |T_C|^2 / (|T_C|^2 + |T_D|^2) per player; 1/2 where both vanish."""
    mc, md = np.abs(T[..., 0]) ** 2, np.abs(T[..., 1]) ** 2
    tot = mc + md
    return np.where(tot > 0, mc / np.where(tot > 0, tot, 1.0), 0.5)


def run(cond: dict[str, np.ndarray], n: int = N) -> tuple[
        Float[np.ndarray, "n1 batch 2"], Float[np.ndarray, "n1 batch 2"], Int[np.ndarray, "batch 2"]]:
    """cond: dict of equal-length arrays: k (kernel 0..4), g (game), ro (readout 0..2), p0 (B,2),
    kappa, ptype (0..4), t0, L.  Returns P (n+1,B,2), R (n+1,B,2), dead (B,2)."""
    k, g, ro = cond["k"], cond["g"], cond["ro"]
    B = len(k)
    p = cond["p0"].astype(float).copy()
    qhat = p[:, ::-1].copy()
    R = np.full((B, 2), R0)
    S = np.zeros((B, 2, 2))
    Jh = np.zeros((n, B, 2, 2), complex)
    W = np.stack([kernel_weights(a, n) for a in ALPHAS])
    groups = [np.where(k == i)[0] for i in range(4)]
    alpha = np.where(k < 4, np.array(ALPHAS + [1.0])[k], 1.0)[:, None, None]
    P = np.zeros((n + 1, B, 2)); P[0] = p
    Rh = np.zeros((n + 1, B, 2)); Rh[0] = R
    dead = np.full((B, 2), -1)
    Ag = A[g]                                                   # (B, 2 players, own, opp)
    pt, t0, L, kap = cond["ptype"], cond["t0"], cond["L"], cond["kappa"]
    lin, bE, bEP = ro == 0, ro == 1, ro == 2
    for t in range(n):
        on = (pt > 0) & (t >= t0) & (t < t0 + L)
        q_true = p[:, ::-1]
        q_seen = q_true.copy()
        q_seen[on & (pt == 1), 0] = 0.0
        q_seen[on & (pt == 2), 0] = 1.0
        d = np.maximum(0.0, (R0 - R) / R0)
        eta = 1.0 / (1.0 + kap[:, None] * d)
        qhat = qhat + eta * (q_seen - qhat)
        extra = np.zeros((B, 2, 2))
        extra[on & (pt == 3), 0, 0] = -4.0
        extra[on & (pt == 4), 0, 0] = +4.0
        u_seen = np.einsum("bpij,bpj->bpi", Ag, np.stack([qhat, 1 - qhat], -1)) + extra
        u_true = np.einsum("bpij,bpj->bpi", Ag, np.stack([q_true, 1 - q_true], -1)) + extra
        S += u_seen
        J = np.empty((B, 2, 2), complex)
        J[lin] = u_seen[lin]
        J[bE] = np.exp(u_seen[bE] / TAU_E)
        J[bEP] = 0.5 * np.exp(u_seen[bEP] / TAU_E) + 0.5 * np.exp(1j * S[bEP] / HBAR)
        Jh[t] = J
        T = J.copy()                                            # ref: T = J
        for i, idx in enumerate(groups):
            if len(idx) == 0:
                continue
            T[idx] = cal_memory(ALPHAS[i], W[i, :t + 1], Jh[t::-1][:, idx])
        R = R + p * u_true[..., 0] + (1 - p) * u_true[..., 1]
        newly = (R <= 0) & (dead < 0)
        dead[newly] = t + 1
        pn = np.empty_like(p)
        dl = (T[lin, :, 0] - T[lin, :, 1]).real
        pn[lin] = 1.0 / (1.0 + np.exp(-np.clip(BETA * dl, -60, 60)))
        bo = ~lin
        pn[bo] = born_readout(T[bo])
        p = pn
        P[t + 1] = p
        Rh[t + 1] = R
    return P, Rh, dead


def classify(P):
    tail = P[-N // 3:]
    mean = tail.mean(0)
    swing = (tail.max(0) - tail.min(0)).max(-1)
    out = np.full(mean.shape[0], "X", dtype="<U1")
    out[(mean > 0.9).all(-1)] = "C"
    out[(mean < 0.1).all(-1)] = "D"
    out[swing > 0.3] = "~"
    return out


def grid(**axes):
    names = list(axes)
    mesh = np.meshgrid(*[np.arange(len(axes[a])) for a in names], indexing="ij")
    return {a: np.asarray(axes[a])[m.ravel()] for a, m in zip(names, mesh)}, mesh[0].shape


def build(c, B):
    p0 = c.pop("p0s")
    c["p0"] = np.stack([p0, p0], -1)
    for key, val in dict(kappa=0.0, ptype=0, t0=0, L=0).items():
        c.setdefault(key, np.full(B, val))
    return c


# --------------------------------------------------------------------------- sections
def section_1_2():
    p0s = np.linspace(0, 1, 11)
    c, shape = grid(kappa=[0.0, 2.0, 8.0], ro=[0, 1, 2], k=range(5), g=range(4), p0s=p0s)
    B = len(c["k"])
    c = build(c, B)
    t = time.time()
    P, R, dead = run(c)
    print(f"[sections 1-2: {B} runs x {N} rounds in {time.time() - t:.0f} s]\n")
    cls = classify(P).reshape(shape)
    ex = (dead >= 0).any(-1).reshape(shape)
    pend = P[-N // 3:].mean(0).reshape(shape + (2,))
    for ki, kap in enumerate([0.0, 2.0, 8.0]):
        if ki == 0:
            print("1. Readouts, kappa = 0.  End state per start p0 = 0, 0.1, ..., 1  "
                  "(C coop, D defect, X mixed/asymmetric, ~ cycling; lowercase = someone exhausted)")
        else:
            print(f"2. Observer feedback kappa = {kap:g}")
        for ri, rn in enumerate(READOUTS):
            print(f"   readout {rn}")
            print(f"   {'':>16}" + "".join(f"{lab:>14}" for lab in LABELS))
            for gi, gn in enumerate(GNAMES):
                cells = []
                for kk in range(5):
                    s = "".join(ch.lower() if e else ch for ch, e in
                                zip(cls[ki, ri, kk, gi], ex[ki, ri, kk, gi]))
                    cells.append(f"{s:>14}")
                print(f"   {gn:>16}" + "".join(cells))
        print()
    # mixed end states worth seeing: p1, p2 at p0 = 0.5
    print("   End (p1, p2) from p0 = 0.5, kappa = 0:")
    for ri, rn in enumerate(READOUTS):
        row = []
        for gi, gn in enumerate(GNAMES):
            row.append(gn.split()[0] + " " + " ".join(
                f"{pend[0, ri, kk, gi, 5, 0]:.2f}/{pend[0, ri, kk, gi, 5, 1]:.2f}" for kk in range(5)))
        print(f"   {rn:>6}: " + " | ".join(row))
    print(f"   (order within each game: {', '.join(LABELS)})\n")


def section_3():
    Ls = [0, 4, 16, 64]
    c, shape = grid(ro=[0, 1, 2], k=range(5), g=range(4), p0s=[0.95, 0.05],
                    ptype=range(1, 5), L=Ls)
    B = len(c["k"])
    c = build(c, B)
    c["t0"] = np.full(B, 300)
    c["ptype"] = np.where(c["L"] == 0, 0, c["ptype"])               # L = 0 rows are the twins
    t = time.time()
    P, R, dead = run(c)
    print(f"[section 3: {B} runs x {N} rounds in {time.time() - t:.0f} s]\n")
    Pr = P.reshape((N + 1,) + shape + (2,))
    cls = classify(P).reshape(shape)
    print("3. Perturbations on P1 at round 300 for L rounds; end state vs the unperturbed twin.")
    print("   cell = twin end -> perturbed end for L = 4, 16, 64; '.' = same end state as twin.")
    print("   then |p - p_twin| (P1, P2 max) at round 1000 for L = 64.")
    for si, sn in enumerate(["start p0 = 0.95 (cooperating)", "start p0 = 0.05 (defecting)"]):
        print(f"   {sn}")
        for ri, rn in enumerate(READOUTS):
            print(f"   readout {rn}")
            print(f"   {'':>16}{'perturb':>9}" + "".join(f"{lab:>18}" for lab in LABELS))
            for gi, gn in enumerate(GNAMES):
                for pi, pn in enumerate(PTYPES[1:]):
                    cells = []
                    for kk in range(5):
                        twin = cls[ri, kk, gi, si, pi, 0]
                        ends = "".join("." if cls[ri, kk, gi, si, pi, li] == twin
                                       else cls[ri, kk, gi, si, pi, li] for li in (1, 2, 3))
                        dev = np.abs(Pr[-1, ri, kk, gi, si, pi, 3] - Pr[-1, ri, kk, gi, si, pi, 0]).max()
                        cells.append(f"{twin}>{ends} {dev:9.1e}")
                    name = gn if pi == 0 else ""
                    print(f"   {name:>16}{pn:>9}" + "".join(f"{x:>18}" for x in cells))
        print()
    # decay of the residual for the persistent cases: G1, readout bornE, rumor-, L = 16, start coop
    print("   Residual |p1 - p1_twin| after a perturbation that did NOT flip the end state")
    print("   (G1 stag hunt, start 0.95, L = 4): rounds after the window closes")
    tt = [10, 30, 100, 300, 690]
    for ri, rn in enumerate(READOUTS):
        for pi, pn in enumerate(PTYPES[1:]):
            line = []
            for kk in range(5):
                dv = [abs(Pr[304 + x, ri, kk, 0, 0, pi, 1, 0] - Pr[304 + x, ri, kk, 0, 0, pi, 0, 0]) for x in tt]
                line.append(" ".join(f"{v:7.0e}" for v in dv))
            print(f"   {rn:>6} {pn:>8}  " + " | ".join(line))
    print(f"   (per kernel {', '.join(LABELS)}; columns +{tt} rounds)\n")
    return Pr, shape


def figure(Pr, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: figure skipped")
        return
    cols = ["#1b6ca8", "#2a9d8f", "#e9a23b", "#c8553d", "#777777"]
    t = np.arange(N + 1)
    fig, ax = plt.subplots(3, 4, figsize=(18, 10), sharex=True, sharey=True)
    for ri, rn in enumerate(READOUTS):
        for pi, pn in enumerate(PTYPES[1:]):
            a = ax[ri, pi]
            for kk, lab in enumerate(LABELS):
                a.plot(t, Pr[:, ri, kk, 0, 0, pi, 3, 0], color=cols[kk], lw=1.2,
                       ls="--" if lab == "ref" else "-", label=lab)
                a.plot(t, Pr[:, ri, kk, 0, 0, pi, 0, 0], color=cols[kk], lw=0.7, alpha=0.35)
            a.axvspan(300, 364, color="k", alpha=0.08)
            a.set_title(f"{rn}: {pn}, 64 rounds", fontsize=10)
            a.set_ylim(-0.03, 1.03)
        ax[ri, 0].set_ylabel("P1 cooperation")
    for a in ax[-1]:
        a.set_xlabel("round")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Stag hunt from p0 = 0.95: perturbation on P1 in the grey window "
                 "(bold) vs unperturbed twin (faint)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"figure: {path}")


def main():
    global BETA, TAU_E
    args = sys.argv[1:]
    for flag in ("--beta", "--tau"):
        if flag in args:
            i = args.index(flag)
            v = float(args[i + 1])
            del args[i:i + 2]
            if flag == "--beta":
                BETA = v
            else:
                TAU_E = v
    print(f"beta = {BETA} (lin), tau_E = {TAU_E} (born: memoryless logit beta = {2 / TAU_E:g}), hbar = {HBAR}\n")
    section_1_2()
    Pr, _ = section_3()
    out = args[0] if args else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "media", "cal_memory_games_tests.png")
    figure(Pr, os.path.normpath(out))


if __name__ == "__main__":
    main()
