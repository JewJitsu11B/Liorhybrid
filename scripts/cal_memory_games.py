#!/usr/bin/env python3
"""The four games of "Rigorous Curiosity", played with the CAL memory kernel at orders
alpha = 0, 0.5, 1.5, 2 -- all sixteen (game, alpha) runs advanced in parallel as one array.

Everything here comes from the post and its poster:

  Games (row player's payoff first, strategies C = cooperate, D = defect)
    G1  Stag hunt                      CC (5,5)   CD (-2,3)   DC (3,-2)   DD (2,2)
    G2  Cost of participation (4)      CC (1,1)   CD (-6,-1)  DC (-1,-6)  DD (-2,-2)
    G3  Cost 4 on cooperators only     CC (1,1)   CD (-6,3)   DC (3,-6)   DD (2,2)
    G4  Extra cost 3 on P1 cooperating CC (2,5)   CD (-5,3)   DC (3,-2)   DD (2,2)

  Memory: the causal accumulation law, one alpha for weight and order,

      T(t) = alpha J(t) - (1 - alpha) (I^alpha J)(t),
      (I^alpha J)(t) = int over the causal past of k(tau) J(t - tau),  k(tau) = tau^(alpha-1)/Gamma(alpha),

  with the transport P and the slot coupling Pi set to the identity (one flat game, no curvature).
  The past J^-(x) is closed (it contains x), so the order-0 integral is the identity and
  T = -J at alpha = 0.  Discretised per round (dt = 1) by integrating k exactly over each lag cell:

      w_j = ((j+1)^alpha - j^alpha) / Gamma(alpha + 1),   j = 0, 1, 2, ...   (w_0 is the present round)

  alpha = 0 gives w = (1, 0, 0, ...); alpha = 1 is excluded by the law and is not run.

  Source current J: for each player, the expected payoff of each own action against the
  opponent's current mixed strategy, J_i(t) = A_i q_i(t), q_i = (p_opp, 1 - p_opp).
  Observer: logit response to the perceived payoff difference,
      p_i(t+1) = sigmoid(beta [T_i(t)_C - T_i(t)_D]).
  Ecology ("if these payoffs represent net resource changes"): each player's resource
      R_i(t+1) = R_i(t) + p_i J_i,C + (1 - p_i) J_i,D,  from R_0; a player is exhausted at R <= 0.

  A memoryless reference (T = J) is run alongside, labelled "ref"; it is not part of the CAL family.

Sections
  A  Kernel weights per alpha: what the present and the past are worth.
  B  Trajectories from p0 = 0.5: final cooperation, oscillation, resources, exhaustion round.
  C  Basins: symmetric starts p0 in [0, 1]; fraction ending in mutual cooperation / defection / cycling.
  D  Linear check of the regimes: the memory law on a constant payoff gap (decay, flip, growth).
  Figure (if matplotlib is present): media/cal_memory_games.png

Usage:  python3 scripts/cal_memory_games.py [--beta B] [figure.png]      (default beta = 1)

Requires numpy; matplotlib optional.
"""
import math
import os
import sys

import numpy as np
from jaxtyping import Float, Inexact, Int

ALPHAS = [0.0, 0.5, 1.5, 2.0]
LABELS = ["a=0", "a=0.5", "a=1.5", "a=2", "ref"]
N_ROUNDS = 240
BETA = 1.0
R0 = 20.0

# A[g, player, own action, opp action]
GAMES = {
    "G1 stag hunt": ([[5, -2], [3, 2]], [[5, -2], [3, 2]]),
    "G2 cost 4 (all)": ([[1, -6], [-1, -2]], [[1, -6], [-1, -2]]),
    "G3 cost 4 on C": ([[1, -6], [3, 2]], [[1, -6], [3, 2]]),
    "G4 cost 3 on P1": ([[2, -5], [3, 2]], [[5, -2], [3, 2]]),
}
GNAMES = list(GAMES)
A = np.array([GAMES[g] for g in GNAMES], dtype=float)          # (4 games, 2 players, 2, 2)


def kernel_weights(alpha: float, n: int) -> Float[np.ndarray, " n"]:
    """w_j = int_j^{j+1} tau^(alpha-1)/Gamma(alpha) dtau, j = 0..n-1 (alpha = 0: delta at j = 0)."""
    j = np.arange(n, dtype=float)
    if alpha == 0.0:
        w = np.zeros(n)
        w[0] = 1.0
        return w
    return ((j + 1) ** alpha - j ** alpha) / math.gamma(alpha + 1)


def cal_memory(
    alpha: float,
    w: Float[np.ndarray, " lag"],
    hist: Inexact[np.ndarray, "lag batch 2 2"],
) -> Inexact[np.ndarray, "batch 2 2"]:
    """The law on one window: T = alpha J(t) - (1 - alpha) sum_j w_j J(t - j); hist[0] is J(t).

    Shapes: lag = rounds of history (the kernel and the history must agree), batch = runs,
    then 2 players x 2 actions.  Real (payoff) or complex (carrier) sources both go through.
    """
    return alpha * hist[0] - (1.0 - alpha) * np.tensordot(w, hist, axes=(0, 0))


def run(p0: Float[np.ndarray, "starts"] | Float[np.ndarray, "starts 2"],
        n_rounds: int = N_ROUNDS, beta: float = BETA) -> dict[str, np.ndarray]:
    """Play all games x all alphas (+ ref) x all starts at once.

    p0: array (S,) of symmetric starting cooperation probabilities, or (S, 2).
    Returns dict of arrays with leading axes (5 kernels, 4 games, S starts, ...).
    """
    p0 = np.asarray(p0, float)
    if p0.ndim == 1:
        p0 = np.stack([p0, p0], axis=-1)
    K, G, S = len(LABELS), len(GNAMES), p0.shape[0]
    W = np.stack([kernel_weights(a, n_rounds) for a in ALPHAS])            # (4, N)

    p = np.broadcast_to(p0, (K, G, S, 2)).copy()
    R = np.full((K, G, S, 2), R0)
    J_hist = np.zeros((n_rounds, K, G, S, 2, 2))                           # source per round
    P = np.zeros((n_rounds + 1, K, G, S, 2)); P[0] = p
    Rh = np.zeros((n_rounds + 1, K, G, S, 2)); Rh[0] = R
    dT = np.zeros((n_rounds, K, G, S, 2))
    dead_at = np.full((K, G, S, 2), -1)

    for t in range(n_rounds):
        q_opp = p[..., ::-1]                                               # opponent coop prob
        qv = np.stack([q_opp, 1 - q_opp], axis=-1)                         # (K,G,S,2,2)
        J = np.einsum("gpij,kgspj->kgspi", A, qv)                          # (K,G,S,2 players,2 actions)
        J_hist[t] = J
        # memory: (I^a J)(t) = sum_j w_j J(t-j), all 4 orders at once
        T = np.empty_like(J)
        for i, a in enumerate(ALPHAS):                                     # lag 0 first
            past = J_hist[t::-1, i].reshape(t + 1, G * S, 2, 2)
            T[i] = cal_memory(a, W[i, :t + 1], past).reshape(G, S, 2, 2)
        T[4] = J[4]                                                        # memoryless reference
        d = T[..., 0] - T[..., 1]
        dT[t] = d
        R = R + p * J[..., 0] + (1 - p) * J[..., 1]
        newly = (R <= 0) & (dead_at < 0)
        dead_at[newly] = t + 1
        p = 1.0 / (1.0 + np.exp(-np.clip(beta * d, -60, 60)))
        P[t + 1] = p
        Rh[t + 1] = R
    return dict(P=P, R=Rh, dT=dT, dead_at=dead_at)


def classify(P: Float[np.ndarray, "t1 kern games starts 2"],
             dT: Float[np.ndarray, "t kern games starts 2"]) -> tuple[np.ndarray, Int[np.ndarray, "kern games starts"]]:
    """End state over the last third: 'C' mutual coop, 'D' mutual defect, 'X' mixed/asymmetric, '~' cycling."""
    tail = P[-N_ROUNDS // 3:]
    flips = (np.diff(np.sign(dT[-N_ROUNDS // 3:]), axis=0) != 0).sum(axis=0).max(axis=-1)
    mean = tail.mean(axis=0)
    out = np.full(mean.shape[:-1], "X", dtype="<U1")
    out[(mean > 0.9).all(-1)] = "C"
    out[(mean < 0.1).all(-1)] = "D"
    out[flips > 4] = "~"
    return out, flips


# --------------------------------------------------------------------------- sections
def section_A():
    print("A. Kernel weights w_j = ((j+1)^a - j^a)/Gamma(a+1).  T = a J - (1-a) sum_j w_j J(t-j)")
    print(f"   {'alpha':>6} {'w_0':>7} {'w_1':>7} {'w_10':>7} {'w_100':>7} {'sum_0^239':>10} "
          f"{'coef on present':>16} {'coef on past':>13}")
    for a in ALPHAS:
        w = kernel_weights(a, N_ROUNDS)
        print(f"   {a:>6} {w[0]:7.3f} {w[1]:7.3f} {w[10]:7.3f} {w[100]:7.3f} {w.sum():10.2f} "
              f"{a - (1 - a) * w[0]:16.3f} {-(1 - a):13.2f}")
    print("   a < 1: the past is SUBTRACTED (weights decay, a=0.5);  a > 1: the past is ADDED with GROWING")
    print("   weights (tau^0.5, tau^1): recency loses to accumulated history.  a = 0: T = -J, no history at all.\n")


def section_B(res):
    print(f"B. Trajectories from p0 = 0.5, beta = {BETA}, R0 = {R0}, {N_ROUNDS} rounds.")
    print("   cells: end state | p1, p2 (mean, last third) | dT sign flips (last third) | resource R1, R2 | exhausted at round")
    P, R, dT, dead = res["P"][:, :, :, 0], res["R"][:, :, :, 0], res["dT"][:, :, :, 0], res["dead_at"][:, :, 0]
    cls, flips = classify(P, dT)
    for g, name in enumerate(GNAMES):
        print(f"   {name}")
        for k, lab in enumerate(LABELS):
            m = P[-N_ROUNDS // 3:, k, g].mean(0)
            r = R[-1, k, g]
            de = dead[k, g]
            ds = ",".join(str(x) if x >= 0 else "-" for x in de)
            print(f"     {lab:>6}  {cls[k, g]}  p=({m[0]:.2f},{m[1]:.2f})  flips={flips[k, g]:3d}  "
                  f"R=({r[0]:9.1f},{r[1]:9.1f})  dead@({ds})")
    print()


def section_C(res, p0s):
    print("C. Basins over symmetric starts p0 = 0..1 (21 values): fraction ending C / D / cycling / other.")
    cls, _ = classify(res["P"], res["dT"])
    dead = (res["dead_at"] >= 0).any(-1)
    head = "".join(f"{lab:>22}" for lab in LABELS)
    print(f"   {'':>16}{head}")
    for g, name in enumerate(GNAMES):
        row = ""
        for k in range(len(LABELS)):
            c = cls[k, g]
            fr = [np.mean(c == s) for s in "CD~X"]
            row += f"   {fr[0]:.2f}/{fr[1]:.2f}/{fr[2]:.2f}/{fr[3]:.2f}"
            row += "*" if dead[k, g].any() else " "
        print(f"   {name:>16}{row}")
    print("   (* = someone is exhausted, R <= 0, for at least one start)")
    # threshold start for mutual cooperation, per game & kernel
    print("   smallest p0 that ends in mutual cooperation:")
    for g, name in enumerate(GNAMES):
        cells = []
        for k in range(len(LABELS)):
            idx = np.where(cls[k, g] == "C")[0]
            cells.append(f"{p0s[idx[0]]:.2f}" if len(idx) else "none")
        print(f"   {name:>16}  " + "  ".join(f"{lab}:{c:>5}" for lab, c in zip(LABELS, cells)))
    print()


def section_D():
    print("D. The law on a constant payoff gap dJ = 1 (from round 0): T(t) = a - (1-a) * sum_{j<=t} w_j")
    print(f"   {'alpha':>6} " + " ".join(f"{'t=' + str(t):>9}" for t in (0, 1, 5, 20, 100, 239)))
    for a in ALPHAS:
        cs = np.cumsum(kernel_weights(a, N_ROUNDS))
        vals = [a - (1 - a) * cs[t] for t in (0, 1, 5, 20, 100, 239)]
        print(f"   {a:>6} " + " ".join(f"{v:9.2f}" for v in vals))
    print("   a=0 and a=0.5: a standing advantage is perceived as its opposite (sign flip: -1, and ~ -t^0.5);")
    print("   a=1.5, 2: it is perceived as ever larger (~ t^1.5, t^2): lock-in.\n")


def figure(res, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: figure skipped")
        return
    P = res["P"][:, :, :, 0]
    R = res["R"][:, :, :, 0]
    cols = ["#1b6ca8", "#2a9d8f", "#e9a23b", "#c8553d", "#777777"]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5), sharex=True)
    t = np.arange(N_ROUNDS + 1)
    for g, name in enumerate(GNAMES):
        for k, lab in enumerate(LABELS):
            ls = "--" if lab == "ref" else "-"
            ax[0, g].plot(t, P[:, k, g, 0], ls, color=cols[k], lw=1.4, label=f"{lab} P1")
            ax[0, g].plot(t, P[:, k, g, 1], ":", color=cols[k], lw=1.0)
            ax[1, g].plot(t, R[:, k, g, 0], ls, color=cols[k], lw=1.4)
            ax[1, g].plot(t, R[:, k, g, 1], ":", color=cols[k], lw=1.0)
        ax[0, g].set_title(name)
        ax[0, g].set_ylim(-0.03, 1.03)
        ax[1, g].axhline(0, color="k", lw=0.6)
        ax[1, g].set_yscale("symlog", linthresh=50)
        ax[1, g].set_xlabel("round")
    ax[0, 0].set_ylabel("P(cooperate)   solid P1, dotted P2")
    ax[1, 0].set_ylabel("resource R (symlog)")
    ax[0, 0].legend(fontsize=8, loc="center right")
    fig.suptitle("CAL memory kernel, orders 0, 0.5, 1.5, 2 (ref: memoryless), start p = 0.5")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"figure: {path}")


def main():
    global BETA
    args = sys.argv[1:]
    if "--beta" in args:
        i = args.index("--beta")
        BETA = float(args[i + 1])
        del args[i:i + 2]
    p0s = np.linspace(0, 1, 21)
    starts = np.concatenate([[0.5], p0s])
    res = run(starts, beta=BETA)
    single = {k: (v[:, :, :, :1] if k != "dead_at" else v[:, :, :1]) for k, v in res.items()}
    basin = {k: (v[:, :, :, 1:] if k != "dead_at" else v[:, :, 1:]) for k, v in res.items()}
    section_A()
    section_B(single)
    section_C(basin, p0s)
    section_D()
    out = args[0] if args else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "media", "cal_memory_games.png")
    figure(single, os.path.normpath(out))


if __name__ == "__main__":
    main()
