#!/usr/bin/env python3
"""The four "Rigorous Curiosity" games run on the carrier algebra, two ways.

Model F (full carrier, canonicalization/FieldTheoretic_SelfAttention_Born_Lorentz_Killing.tex)
  carrier   J = sum_a Z_a e_a in M2(C),  e0 = 1, e_j = -i sigma_j,
            Z_a = A e^{-H_a/tau_E} + B e^{i theta} e^{i S_a/hbar},  A + B = 1,  theta = alpha pi/2
            (theta: the paper's fractional phase, e^{i pi} = -1 at alpha = 2; ref uses theta = 0).
  memory    T = alpha J - (1 - alpha) sum_j w_j J(t - j)   (CAL, real weights, linear in J)
  readout   closure X = T T^dagger,  p(C) = tr(E_C X)/tr X,  E_C = (1 + sigma_z)/2 = (1 + v_z)/2.
  Filling the carrier (a modelling choice, not fixed by the algebra):
            e0 (time):   H_0 = -ubar (expected payoff this round), S_0 = 0 (reference phase)
            e3 (z, the measured C/D axis): H_3 = -ubar, S_3 = u_C - u_D (the round's action of the contrast)
            e1, e2: zero, except the 'reframe' perturbation (Z_1 = i s, off the measured axis).
  Then v_z = 2[Im(conj Z0 Z3) + Im(conj Z1 Z2)] / sum|Z_a|^2  (checked against T T^dagger below), so the
  lean comes from the relative phase of channels 0 and 3, and real Z_a (A = 1) give v = 0, p = 1/2.

Model H (Hilbert-space toy with Lie brackets)
  state     rho on C^2, pure at start, Bloch vector (sqrt(1 - z0^2), 0, z0), z0 = 2 p0 - 1.
  generators  payoff gradient Hg = (u_C - u_D) sigma_z / 2;  reframe Hamiltonian K = phi sigma_x / 2.
  memory    CAL on the Lie algebra: the same weights applied to M = Hg + i K (split back by Hermitian part).
  update    double-bracket flow (Brockett) plus rotation, composed on the group:
            rho <- U rho U^dagger,  U = exp(-eta [rho, Hg_hat] - i K_hat)   (rho' = rho + eta [rho,[rho,Hg]] + ...)
  readout   p(C) = tr(E_C rho).  Unitary steps keep the spectrum: |v| is fixed, only the direction moves.
  Successive rounds compose as group elements, so z- and x-generators do not commute; CAL itself stays linear.

Perturbations on P1 (window [t0, t0 + L)): rumor- / rumor+ (P1 told q = 0 / 1), cost / subsidy (-4 / +4 on
cooperating), reframe (an off-axis signal: Z_1 = i s in F, rotation phi about x in H), filter (active filtering of
P1's incoming state by the boost G = diag(e^{-f/2}, e^{f/2}), det G = 1, the detector unchanged; prejudice as
information distortion, not a change of frame).

Sections: 0 checks; 1 end states; 2 perturbations; 3 order test (non-commuting and commuting pairs);
4 same behaviour, different state.  Usage: python3 scripts/cal_memory_games_carrier.py [--quick]
"""
import math
import os
import sys
import time

import numpy as np
from jaxtyping import Complex, Float

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cal_memory_games import A as PAY, ALPHAS, GNAMES, kernel_weights  # noqa: E402

LABELS = ["a=0", "a=0.5", "a=1.5", "a=2", "ref"]
N = 1000
R0 = 20.0
TAU_E, HBAR, AB = 2.0, 16 / math.pi, 0.5          # hbar: |u_C - u_D| = 8 (largest in the games) -> pi/2
ETA, PHI, S_RF, F_FILT = 0.1, 0.2, 1.0, 0.5
PTYPES = ["none", "rumor-", "rumor+", "cost", "subsidy", "reframe", "filter"]

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.array([[1, 0], [0, -1]], complex)
SIG = np.stack([SX, SY, SZ])
E = np.stack([I2, -1j * SX, -1j * SY, -1j * SZ])          # e0 = 1, e_j = -i sigma_j
EC = (I2 + SZ) / 2
G_FILT = np.diag([math.exp(-F_FILT / 2), math.exp(F_FILT / 2)]).astype(complex)


def carrier(Z: Complex[np.ndarray, "*b 4"]) -> Complex[np.ndarray, "*b 2 2"]:
    return np.einsum("...a,aij->...ij", Z, E)


def bloch(X: Complex[np.ndarray, "*b 2 2"]) -> Float[np.ndarray, "*b 3"]:
    """v = x / t for X = t 1 + x.sigma (X Hermitian, t > 0)."""
    t = np.einsum("...ii->...", X).real / 2
    x = np.einsum("...ij,kji->...k", X, SIG).real / 2
    return x / np.maximum(t, 1e-300)[..., None]


def cal_hist(alpha, w, hist):
    """T = alpha hist[0] - (1 - alpha) sum_j w_j hist[j]   (hist[0] is the present)."""
    return alpha * hist[0] - (1.0 - alpha) * np.tensordot(w, hist, axes=(0, 0))


def su2_exp(X: Complex[np.ndarray, "*b 2 2"]) -> Complex[np.ndarray, "*b 2 2"]:
    """exp of a traceless anti-Hermitian X = -i n.sigma:  cos|n| 1 - i sin|n| nhat.sigma."""
    n = np.einsum("...ij,kji->...k", 1j * X, SIG).real / 2
    r = np.linalg.norm(n, axis=-1)
    s = np.where(r > 0, np.sin(r) / np.where(r > 0, r, 1), 1.0)
    return np.cos(r)[..., None, None] * I2 - 1j * s[..., None, None] * np.einsum("...k,kij->...ij", n, SIG)


# --------------------------------------------------------------------------- one batched run
def run(model, cond, n=N):
    """model 'F' or 'H'.  cond: arrays k, g, p0 (B,), pa, pb (ptype of window a/b), t0a, t0b, L,
    and for F: A (Boltzmann weight), theta_on.  Returns P, Vn (|v|), Cc (concurrence) (n+1,B,2), dead."""
    k, g = cond["k"], cond["g"]
    B = len(k)
    p = np.stack([cond["p0"], cond["p0"]], -1).astype(float)
    qhat = p[:, ::-1].copy()
    R = np.full((B, 2), R0)
    Hh = np.zeros((n, B * 2, 2, 2), complex)                       # history: J (F) or M = Hg + iK (H)
    W = [kernel_weights(a, n) for a in ALPHAS]
    groups = [np.where(np.repeat(k, 2) == i)[0] for i in range(4)]
    Ag = PAY[g]
    alpha = np.array(ALPHAS + [1.0])[k]
    if model == "F":
        Aw = cond["A"][:, None]
        theta = np.where((k < 4) & cond["theta_on"], alpha * math.pi / 2, 0.0)[:, None]
    else:
        z0 = 2 * p - 1
        r = np.stack([np.sqrt(np.clip(1 - z0 ** 2, 0, 1)), np.zeros_like(z0), z0], -1)
        rho = 0.5 * (I2 + np.einsum("bpk,kij->bpij", r, SIG))
    P = np.zeros((n + 1, B, 2)); P[0] = p
    Vn = np.zeros((n + 1, B, 2)); Cc = np.zeros((n + 1, B, 2))
    Vn[0] = 1.0 if model == "H" else 0.0
    dead = np.full((B, 2), -1)
    for t in range(n):
        act = np.zeros(B, int)
        ina = (t >= cond["t0a"]) & (t < cond["t0a"] + cond["L"])
        inb = (t >= cond["t0b"]) & (t < cond["t0b"] + cond["L"])
        act[ina] = cond["pa"][ina]
        act[inb] = cond["pb"][inb]
        q_true = p[:, ::-1]
        q_seen = q_true.copy()
        q_seen[act == 1, 0] = 0.0
        q_seen[act == 2, 0] = 1.0
        qhat = q_seen
        extra = np.zeros((B, 2, 2))
        extra[act == 3, 0, 0] = -4.0
        extra[act == 4, 0, 0] = +4.0
        u_seen = np.einsum("bpij,bpj->bpi", Ag, np.stack([qhat, 1 - qhat], -1)) + extra
        u_true = np.einsum("bpij,bpj->bpi", Ag, np.stack([q_true, 1 - q_true], -1)) + extra
        du = u_seen[..., 0] - u_seen[..., 1]
        rf = (act == 5)
        filt = (act == 6)
        if model == "F":
            ubar = p * u_seen[..., 0] + (1 - p) * u_seen[..., 1]
            a = Aw * np.exp(ubar / TAU_E)
            bph = (1 - Aw) * np.exp(1j * theta)
            Z = np.zeros((B, 2, 4), complex)
            Z[..., 0] = a + bph
            Z[..., 3] = a + bph * np.exp(1j * du / HBAR)
            Z[rf, 0, 1] = 1j * S_RF
            J = carrier(Z)
            J[filt, 0] = G_FILT @ J[filt, 0]
            M = J
        else:
            M = np.einsum("bp,ij->bpij", du / 2, SZ).astype(complex)
            M[rf, 0] += 1j * (PHI / 2) * SX
        Hh[t] = M.reshape(B * 2, 2, 2)
        T = Hh[t].copy()
        for i, idx in enumerate(groups):
            if len(idx):
                T[idx] = cal_hist(ALPHAS[i], W[i][:t + 1], Hh[t::-1][:, idx])
        T = T.reshape(B, 2, 2, 2)
        R = R + p * u_true[..., 0] + (1 - p) * u_true[..., 1]
        newly = (R <= 0) & (dead < 0)
        dead[newly] = t + 1
        if model == "F":
            X = T @ np.conj(np.swapaxes(T, -1, -2))
            v = bloch(X)
        else:
            Hg = (T + np.conj(np.swapaxes(T, -1, -2))) / 2
            Kh = (T - np.conj(np.swapaxes(T, -1, -2))) / 2j
            Om = rho @ Hg - Hg @ rho
            U = su2_exp(-ETA * Om - 1j * Kh)
            rho = U @ rho @ np.conj(np.swapaxes(U, -1, -2))
            if filt.any():
                rf_ = G_FILT @ rho[filt, 0] @ G_FILT.conj().T
                rho[filt, 0] = rf_ / np.einsum("bii->b", rf_).real[:, None, None]
            rho = (rho + np.conj(np.swapaxes(rho, -1, -2))) / 2
            v = bloch(rho)
        vn = np.linalg.norm(v, axis=-1)
        p = np.clip((1 + v[..., 2]) / 2, 0.0, 1.0)
        P[t + 1], Vn[t + 1], Cc[t + 1] = p, vn, np.sqrt(np.clip(1 - vn ** 2, 0, 1))
    return P, Vn, Cc, dead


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
    c = {a: np.asarray(axes[a])[m.ravel()] for a, m in zip(names, mesh)}
    B = len(c[names[0]])
    for key, val in dict(pa=0, pb=0, t0a=0, t0b=0, L=0, A=AB, theta_on=True).items():
        c.setdefault(key, np.full(B, val))
    return c, mesh[0].shape


# --------------------------------------------------------------------------- sections
def section_0():
    print("0. Checks of the algebra used (numerical; random complex Z_a, 10^4 samples)")
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(10000, 4)) + 1j * rng.normal(size=(10000, 4))
    J = carrier(Z)
    X = J @ np.conj(np.swapaxes(J, -1, -2))
    t = np.einsum("bii->b", X).real / 2
    sumsq = (np.abs(Z) ** 2).sum(-1)
    v = bloch(X)
    vz_formula = 2 * (np.imag(np.conj(Z[:, 0]) * Z[:, 3]) + np.imag(np.conj(Z[:, 1]) * Z[:, 2])) / sumsq
    v2_formula = 1 - np.abs((Z ** 2).sum(-1)) ** 2 / sumsq ** 2
    lag = 4 * sum(np.imag(Z[:, a] * np.conj(Z[:, b])) ** 2 for a in range(4) for b in range(a + 1, 4)) / sumsq ** 2
    pE = np.einsum("ij,bji->b", EC, X).real / (2 * t)
    print(f"   1/2 tr JJ+ = sum|Z|^2            max err {np.abs(t - sumsq).max():.1e}")
    print(f"   det J = sum Z^2                   max err {np.abs(np.linalg.det(J) - (Z ** 2).sum(-1)).max():.1e}")
    print(f"   v^2 = 1 - |det J|^2/(sum|Z|^2)^2   max err {np.abs((v ** 2).sum(-1) - v2_formula).max():.1e}")
    print(f"   v^2 = 4 sum Im(Za conj Zb)^2/...   max err {np.abs((v ** 2).sum(-1) - lag).max():.1e}")
    print(f"   v_z = 2[Im(Z0* Z3)+Im(Z1* Z2)]/... max err {np.abs(v[:, 2] - vz_formula).max():.1e}")
    print(f"   tr(E_C X)/tr X = (1 + v_z)/2       max err {np.abs(pE - (1 + v[:, 2]) / 2).max():.1e}")
    Zr = rng.normal(size=(10000, 4))
    Xr = carrier(Zr) @ np.conj(np.swapaxes(carrier(Zr), -1, -2))
    print(f"   real Z_a: |v| max                  {np.linalg.norm(bloch(Xr), axis=-1).max():.1e}  (expect 0)")
    # group commutator vs Lie bracket, for the two generators used in H
    print("   group commutator U_A U_B U_A^-1 U_B^-1 vs 1 + eps*delta [A,B]   (A = -i sz/2, B = -i sx/2)")
    Aa, Bb = -0.5j * SZ, -0.5j * SX
    for eps in [0.2, 0.1, 0.05]:
        UA, UB = su2_exp(eps * Aa), su2_exp(eps * Bb)
        comm = UA @ UB @ np.conj(UA.T) @ np.conj(UB.T)
        lie = I2 + eps * eps * (Aa @ Bb - Bb @ Aa)
        print(f"     eps = delta = {eps:4.2f}:  |gc - 1| = {np.abs(comm - I2).max():.2e}   "
              f"|gc - (1 + e d [A,B])| = {np.abs(comm - lie).max():.2e}  (third order: ratio ~ eps)")
    # H update: double bracket raises tr(rho Hg), keeps the spectrum
    rho = 0.5 * (I2 + 0.6 * SX + 0.3 * SZ)
    Hg = 1.5 * SZ
    Om = rho @ Hg - Hg @ rho
    U = su2_exp(-0.01 * Om)
    r2 = U @ rho @ U.conj().T
    print(f"   double bracket step: tr(rho Hg) {np.trace(rho @ Hg).real:.4f} -> {np.trace(r2 @ Hg).real:.4f}, "
          f"eigenvalues {np.linalg.eigvalsh(rho).round(6)} -> {np.linalg.eigvalsh(r2).round(6)}")
    # active filter: det kept, trace and purity changed
    Xf = G_FILT @ X[:3] @ G_FILT.conj().T
    print(f"   filter G (det 1): det X kept, max err {np.abs(np.linalg.det(Xf) - np.linalg.det(X[:3])).max():.1e}; "
          f"tr X changed by {np.abs(np.einsum('bii->b', Xf) - np.einsum('bii->b', X[:3])).max():.2f}\n")


def section_1():
    p0s = np.linspace(0.05, 0.95, 10)
    out = {}
    for model, variants in [("F", [("A=B=1/2, theta = alpha pi/2", AB, True),
                                   ("A=B=1/2, theta = 0", AB, False),
                                   ("A = 1 (Boltzmann only)", 1.0, True)]),
                            ("H", [("eta = 0.1", AB, True)])]:
        for vname, Aval, th in variants:
            c, shape = grid(k=range(5), g=range(4), p0=p0s)
            B = len(c["k"])
            c["A"] = np.full(B, Aval); c["theta_on"] = np.full(B, th)
            t = time.time()
            P, Vn, Cc, dead = run(model, c)
            cls = classify(P).reshape(shape)
            ex = (dead >= 0).any(-1).reshape(shape)
            print(f"1{model}. model {model}, {vname}  [{B} runs, {time.time() - t:.0f} s]  "
                  "end state per start p0 = 0.05..0.95")
            print(f"   {'':>16}" + "".join(f"{lab:>12}" for lab in LABELS))
            for gi, gn in enumerate(GNAMES):
                print(f"   {gn:>16}" + "".join(
                    f"{''.join(ch.lower() if e else ch for ch, e in zip(cls[kk, gi], ex[kk, gi])):>12}"
                    for kk in range(5)))
            tail = P[-N // 3:].mean(0).reshape(shape + (2,))
            vt = Vn[-1].reshape(shape + (2,))
            print("   end p1/p2 and |v|1 from p0 = 0.55:  " + " | ".join(
                gn.split()[0] + " " + " ".join(f"{tail[kk, gi, 5, 0]:.2f}/{tail[kk, gi, 5, 1]:.2f}"
                                               f"({vt[kk, gi, 5, 0]:.2f})" for kk in range(5))
                for gi, gn in enumerate(GNAMES)))
            print()
            out[(model, vname)] = (P, Vn, Cc, shape)
    return out


def section_2(model):
    Ls = [0, 4, 16, 64]
    c, shape = grid(k=range(5), g=range(4), p0=[0.95, 0.05], pa=range(1, 7), L=Ls)
    c["t0a"] = np.full(len(c["k"]), 300)
    c["t0b"] = np.full(len(c["k"]), 10 ** 9)
    c["pa"] = np.where(c["L"] == 0, 0, c["pa"])
    t = time.time()
    P, Vn, Cc, dead = run(model, c)
    print(f"2{model}. Perturbations on P1 at round 300, model {model}  [{len(c['k'])} runs, {time.time() - t:.0f} s]")
    print("   cell = twin end > end for L = 4,16,64 ('.' same), then max |p - p_twin| at round 1000 (L = 64)")
    Pr = P.reshape((N + 1,) + shape + (2,))
    cls = classify(P).reshape(shape)
    for si, sn in enumerate(["start 0.95", "start 0.05"]):
        print(f"   {sn}")
        print(f"   {'':>16}{'perturb':>9}" + "".join(f"{lab:>16}" for lab in LABELS))
        for gi, gn in enumerate(GNAMES):
            for pi, pn in enumerate(PTYPES[1:]):
                cells = []
                for kk in range(5):
                    tw = cls[kk, gi, si, pi, 0]
                    ends = "".join("." if cls[kk, gi, si, pi, li] == tw else cls[kk, gi, si, pi, li] for li in (1, 2, 3))
                    dev = np.abs(Pr[-1, kk, gi, si, pi, 3] - Pr[-1, kk, gi, si, pi, 0]).max()
                    cells.append(f"{tw}>{ends} {dev:7.0e}")
                print(f"   {gn if pi == 0 else '':>16}{pn:>9}" + "".join(f"{x:>16}" for x in cells))
    print()
    return Pr, shape


def section_3():
    """Two windows of 16 rounds back to back, both orders, against the twin.
    Non-commuting pair: subsidy (z) and reframe (x).  Commuting control: subsidy and rumor- (both z)."""
    pairs = [("subsidy", "reframe"), ("subsidy", "rumor-"), ("filter", "reframe")]
    print("3. Order test: windows [300,316) and [316,332); A>B vs B>A.  Entries: end p1 (A>B), end p1 (B>A),")
    print("   |p1(A>B) - p1(B>A)| at round 340 (just after) and at round 1000.  G1 stag hunt and G4, start 0.55.")
    for model in ["F", "H"]:
        rows = []
        for a_name, b_name in pairs:
            ia, ib = PTYPES.index(a_name), PTYPES.index(b_name)
            c, shape = grid(k=range(5), g=[0, 3], order=[0, 1])
            B = len(c["k"])
            c["p0"] = np.full(B, 0.55)
            c["L"] = np.full(B, 16)
            c["pa"] = np.where(c["order"] == 0, ia, ib)
            c["pb"] = np.where(c["order"] == 0, ib, ia)
            c["t0a"] = np.full(B, 300); c["t0b"] = np.full(B, 316)
            P, Vn, Cc, dead = run(model, c)
            Pr = P.reshape((N + 1,) + shape + (2,))
            rows.append((a_name, b_name, Pr))
        print(f"   model {model}")
        for a_name, b_name, Pr in rows:
            for gi, gn in enumerate([GNAMES[0], GNAMES[3]]):
                cells = []
                for kk in range(5):
                    d340 = abs(Pr[340, kk, gi, 0, 0] - Pr[340, kk, gi, 1, 0])
                    d1k = abs(Pr[-1, kk, gi, 0, 0] - Pr[-1, kk, gi, 1, 0])
                    cells.append(f"{Pr[-1, kk, gi, 0, 0]:.2f},{Pr[-1, kk, gi, 1, 0]:.2f} {d340:6.0e} {d1k:6.0e}")
                print(f"   {a_name + '/' + b_name if gi == 0 else '':>16} {gn.split()[0]:>3} " + " | ".join(cells))
        print(f"   (per kernel {', '.join(LABELS)})")
    print()


def section_4(s1):
    """Same behaviour, different state: F runs whose end p(C) agree within 0.02 but whose |v| differ."""
    P, Vn, Cc, shape = s1[("F", "A=B=1/2, theta = alpha pi/2")]
    p = P[-1].reshape(-1); vn = Vn[-1].reshape(-1); cc = Cc[-1].reshape(-1)
    idx = np.argsort(p)
    print("4. Same behaviour, different internal state (model F end states, all runs, both players)")
    for lo, hi in [(0.0, 0.05), (0.45, 0.55), (0.95, 1.0)]:
        sel = (p >= lo) & (p <= hi)
        if sel.sum() == 0:
            continue
        print(f"   p(C) in [{lo:.2f},{hi:.2f}]: {sel.sum():4d} states, |v| from {vn[sel].min():.2f} to {vn[sel].max():.2f}, "
              f"concurrence C = sqrt(1 - v^2) from {cc[sel].min():.2f} to {cc[sel].max():.2f}")
    del idx
    print()


def main():
    t = time.time()
    section_0()
    s1 = section_1()
    section_2("F")
    section_2("H")
    section_3()
    section_4(s1)
    print(f"[total {time.time() - t:.0f} s]")


if __name__ == "__main__":
    main()
