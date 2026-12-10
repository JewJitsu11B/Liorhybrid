"""O -> G2 -> F4: root-diagram animation.

O   : octonion basis = vertices of {0,1}^3 (Fano lines = triples a^b^c = 0).
O->G2: project the cube along its body diagonal. 000 (=1) and 111 (=e7) go to 0,
       one-bit vertices -> weights of 3, two-bit vertices -> weights of 3bar
       (the six short roots, |.| = sqrt(2/3)). Long roots e_i - e_j (|.| = sqrt2)
       are the 6 face diagonals perpendicular to (1,1,1). Long root e1-e2 vs cube axis e1: cos = 1/sqrt2.
G2->F4: the 48 F4 roots projected onto the triality-fixed plane of D4 land on the
       hexagram (long x1, short x6, origin x6); the projection plane is then
       rotated in R^4 onto the F4 Coxeter plane.
"""
import itertools, re, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Circle, Wedge, FancyArrowPatch
from matplotlib.collections import LineCollection
from scipy.spatial.transform import Rotation, Slerp
from scipy.linalg import logm, expm

W, H, DPI, FPS = 1920, 1080, 120, 30
OUT = sys.argv[1] if len(sys.argv) > 1 else "o_g2_f4.mp4"

BG = "#07070d"; FG = "#eeeef6"; DIM = "#a9a9c0"
C_LONG = "#9ccfff"; C_SHORT = "#ffa6d2"; C_ORIG = "#ffffff"
C_V, C_S, C_C = "#ffa6d2", "#ffc69c", "#b5dcae"   # 8v, 8s, 8c

def xy(p) -> tuple[float, float]:
    return float(p[0]), float(p[1])

def ease(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def seg(t, a, b):
    return ease((t - a) / (b - a))

# ---------------------------------------------------------------- O / G2 (3D)
bits: list[tuple[int, ...]] = list(itertools.product((0, 1), repeat=3))
vid = {b: int("".join(map(str, b)), 2) for b in bits}      # 000->0 ... 111->7
cube = {b: np.array(b, float) for b in bits}
name = {0: "1", 7: "e$_7$"}
# remaining labels e1..e6 by binary value; lines through 111 pair b with ~b
for b in bits:
    if vid[b] not in name:
        name[vid[b]] = "e$_{%d}$" % vid[b]
edges = [(a, b) for a in bits for b in bits if a < b and sum(x != y for x, y in zip(a, b)) == 1]
longroots3 = [np.eye(3)[i] - np.eye(3)[j] for i in range(3) for j in range(3) if i != j]

n = np.ones(3) / np.sqrt(3)
# final camera: rows = screen x, screen y, depth(view dir)
sx = np.array([1, -1, 0]) / np.sqrt(2)              # e1-e2 horizontal
sy = np.cross(n, sx)
R_end = np.stack([sx, sy, n])
R_start = (Rotation.from_euler("xyz", [-62, 8, -38], degrees=True)).as_matrix()
slerp = Slerp([0, 1], Rotation.from_matrix([R_start, R_end]))
centre = np.array([.5, .5, .5])

def cam(t):
    return slerp([t])[0].as_matrix()

def proj3(R, p, s):
    q = R @ (p - centre * s)
    return q[0], q[1]

# ---------------------------------------------------------------- F4 (4D)
F4_list: list[np.ndarray] = []
kind: list[str] = []
for i, j in itertools.combinations(range(4), 2):
    for si in (1, -1):
        for sj in (1, -1):
            v = np.zeros(4); v[i] = si; v[j] = sj; F4_list.append(v); kind.append("D4")
for i in range(4):
    for s in (1, -1):
        v = np.zeros(4); v[i] = s; F4_list.append(v); kind.append("8v")
for sg in itertools.product((.5, -.5), repeat=4):
    F4_list.append(np.array(sg)); kind.append("8s" if sum(x < 0 for x in sg) % 2 == 0 else "8c")
F4 = np.array(F4_list)
kcol = {"D4": C_LONG, "8v": C_V, "8s": C_S, "8c": C_C}

a2 = np.array([0, 1, -1, 0.]); w = np.array([1, -1, 2, 0.])
u1 = a2 / np.linalg.norm(a2); w = w - (w @ u1) * u1; u2 = w / np.linalg.norm(w)
P0 = np.stack([u1, u2])

# align P0 with the 2D picture of G2 from the cube stage
g2_long2d = np.array([proj3(R_end, v, 0) for v in longroots3])
def best_align(P):
    X = F4 @ P.T
    lx = X[np.isclose(np.linalg.norm(X, axis=1), np.sqrt(2))]
    for refl in (np.eye(2), np.diag([1, -1])):
        for th in np.linspace(0, 2 * np.pi, 720, endpoint=False):
            Rt = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ refl
            Y = lx @ Rt.T
            if all(np.min(np.linalg.norm(Y - g, axis=1)) < 1e-6 for g in g2_long2d):
                return Rt @ P
    raise RuntimeError("alignment failed")
P0 = best_align(P0)

# F4 Coxeter plane
simple = np.array([[0, 1, -1, 0], [0, 0, 1, -1], [0, 0, 0, 1], [.5, -.5, -.5, -.5]])
def refl(a):
    return np.eye(4) - 2 * np.outer(a, a) / (a @ a)
Cx = np.eye(4)
for a in simple: Cx = Cx @ refl(a)
ev, evec = np.linalg.eig(Cx)
k = np.argmin(np.abs(ev - np.exp(2j * np.pi / 12)))
p1, p2 = evec[:, k].real, evec[:, k].imag
p1 /= np.linalg.norm(p1); p2 -= (p2 @ p1) * p1; p2 /= np.linalg.norm(p2)
P1 = np.stack([p1, p2])

def complete(P):
    M = np.vstack([P, np.random.default_rng(0).normal(size=(2, 4))])
    Q, _ = np.linalg.qr(M.T)
    Q = Q.T
    Q[:2] = P
    # Gram-Schmidt rest against P
    for r in (2, 3):
        v = Q[r] - sum((Q[r] @ Q[s]) * Q[s] for s in range(r))
        Q[r] = v / np.linalg.norm(v)
    return Q
B0, B1 = complete(P0), complete(P1)
M = B1.T @ B0
if np.linalg.det(M) < 0:
    B1[3] *= -1; M = B1.T @ B0
L = np.real(logm(M))
def Pt(t):
    return P0 @ expm(t * L).T     # Pt(1) = P0 M^T = P1
assert np.allclose(Pt(1), P1, atol=1e-6)
def _edges(idx, d):
    V = F4[idx]
    return [(idx[i], idx[j]) for i in range(len(idx)) for j in range(i + 1, len(idx))
            if abs(np.linalg.norm(V[i] - V[j]) - d) < 1e-9]
_kind = np.array(kind)
EL = _edges(np.where(_kind == "D4")[0], np.sqrt(2))     # 24-cell, 96 edges
ES = _edges(np.where(_kind != "D4")[0], 1.0)            # dual 24-cell, 96 edges
assert len(EL) == 96 and len(ES) == 96
X_end = F4 @ P1.T
scale_end = 1.0 / np.max(np.linalg.norm(X_end, axis=1)) * np.sqrt(2)

# ---------------------------------------------------------------- timeline (s)
T = dict(title=(0, 3.5), cube=(3.5, 11), fold=(11, 18), g2=(18, 26),
         step=(26, 30), f4in=(30, 38), spread=(38, 47), hold=(47, 53), coda=(53, 70))
DUR = 70

# ---------------------------------------------------------------- appendix readouts
C_GEO, C_SPEC, C_MIX = "#8fe3ff", "#f2b6ff", "#ffe39a"
D_IR = 27 + 1 / np.sqrt(2) + 1 / 14 - 1 / (133 * 61)
A0 = 133 + 4 + 1 / D_IR
AMZ = 128 - 1 / 14 - 1 / 14000
MH = 246.22 * 28 / 55 - 14 * np.sqrt(2) / 100
RUNGS = [r"$\mathbb{R}$", r"$\mathbb{C}$", r"$\mathbb{H}$", r"$\mathbb{O}$", r"$G_2$",
         r"$F_4\cdot\mathfrak{h}_3(\mathbb{O})$", r"$E_6$", r"$E_7$", r"$E_8$"]
RUNG_ON = [3.5, 3.5, 3.5, 3.5, 18, 30, 55, 57, 59]
COLX = [0.075 + i * 0.0925 for i in range(9)]
TRACKY = [0.145, 0.095, 0.045]
TRACKS = [r"$\alpha^{-1}(0)$", r"$\alpha^{-1}(M_Z)$", r"$m_H$"]
# (track, rung, dx, text, channel, time lit)
CHIPS = [(0, 2, 0, r"$+4$", C_GEO, 61),
         (0, 4, -.024, r"$1/\sqrt{2}$", C_GEO, 5.3),
         (0, 4, .024, r"$1/14$", C_SPEC, 20.5),
         (0, 5, 0, r"$27$", C_GEO, 34.5),
         (0, 7, -.036, r"$133$", C_SPEC, 57),
         (0, 7, .022, r"$-1/(133\cdot61)$", C_MIX, 57),
         (1, 4, -.03, r"$-1/14$", C_SPEC, 20.5),
         (1, 4, .03, r"$-1/14000$", C_MIX, 23),
         (1, 8, 0, r"$128$", C_SPEC, 59),
         (2, 4, 0, r"$-14\sqrt{2}/100$", C_MIX, 23),
         (2, 7, 0, r"$v\cdot28/55$", C_SPEC, 57)]
# path order of each readout through the chain (IR forward, EW backward)
PATHS = [[2, 4, 5, 7], [8, 4], [7, 4]]

def blend(c, a):
    c = np.array(mcolors.to_rgb(c)); b = np.array(mcolors.to_rgb(BG))
    return tuple(b + (c - b) * a)

def winding(t):
    return (1 * seg(t, *T["step"]) + 2 * seg(t, 55, 56.5) + 4 * seg(t, 57, 58.5)
            + 4 * seg(t, 59, 60.5))

def ledger(t, lax):
    a = seg(t, 3.5, 4.5)
    if a <= 0: return
    lax.plot([0.01, 0.99], [0.255, 0.255], color=DIM, lw=.6, alpha=.5 * a)
    # channel legend
    for k, (lab, c) in enumerate([("geometric", C_GEO), ("spectral", C_SPEC), ("mixed", C_MIX)]):
        lax.text(0.012 + k * 0.0, 0.232 - k * 0.0, "", alpha=0)
    lax.text(0.012, 0.228, "geometric", color=C_GEO, fontsize=11, alpha=a, family="DejaVu Serif")
    lax.text(0.012, 0.207, "spectral", color=C_SPEC, fontsize=11, alpha=a, family="DejaVu Serif")
    lax.text(0.012, 0.186, "mixed", color=C_MIX, fontsize=11, alpha=a, family="DejaVu Serif")
    # chain of rungs
    yR = 0.2
    lax.plot([COLX[0], COLX[-1]], [yR, yR], color=DIM, lw=1, alpha=.6 * a)
    last = max([i for i, t0 in enumerate(RUNG_ON) if t >= t0], default=-1)
    for i, x in enumerate(COLX):
        on = seg(t, RUNG_ON[i], RUNG_ON[i] + .8)
        lax.plot([x], [yR], "o", ms=7, color=blend(FG, .25 + .75 * on), alpha=a, zorder=3)
        if i == last:
            pulse = .5 + .5 * np.cos(3 * (t - RUNG_ON[i]))
            lax.plot([x], [yR], "o", ms=13 + 3 * pulse, mfc="none", mec=FG, mew=1.2, alpha=.7 * a)
        lax.text(x, yR + 0.022, RUNGS[i], ha="center", va="bottom", fontsize=13,
                 color=blend(FG, .3 + .7 * on), alpha=a)
    for k, (lab, y) in enumerate(zip(TRACKS, TRACKY)):
        lax.text(0.012, y, lab, va="center", fontsize=13, color=FG, alpha=a)
        lax.plot([COLX[0] - .02, COLX[-1] + .03], [y, y], color=DIM, lw=.4, ls=":", alpha=.4 * a)
    # threads (coda)
    th = seg(t, 61.5, 64.5)
    if th > 0:
        for k, path in enumerate(PATHS):
            xs = [COLX[i] for i in path]; y = TRACKY[k]
            x_end = xs[0] + (xs[-1] - xs[0]) * th
            col = [C_GEO, C_SPEC, C_MIX][0] if k == 0 else FG
            lax.annotate("", xy=(x_end, y - .013), xytext=(xs[0], y - .013),
                         arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, alpha=.9 * a,
                                         shrinkA=0, shrinkB=0, mutation_scale=12))
            if th >= 1:
                lab = "add" if k == 0 else "subtract"
                lax.text((xs[0] + xs[-1]) / 2, y - .03, lab, ha="center", va="center",
                         fontsize=10, color=col, alpha=a, style="italic", family="DejaVu Serif")
    # chips
    for (k, i, dx, s_, c, t0) in CHIPS:
        on = seg(t, t0, t0 + .7)
        flash = np.exp(-max(t - t0, 0) * 2.5) if t >= t0 else 0
        lax.text(COLX[i] + dx, TRACKY[k], s_, ha="center", va="center", fontsize=11,
                 color=blend(c, .35 + .65 * on), alpha=a, zorder=5,
                 bbox=dict(boxstyle="round,pad=0.25", fc=blend(c, .08 + .2 * on),
                           ec=blend(c, .3 + .7 * on), lw=.8 + 2 * flash))

fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
ax = fig.add_axes((0.04, 0.03, 0.56 * 1080 / 1920 * 1.75, 0.94))
ax.set_aspect("equal")

def txt(x, y, s, size=17, color=FG, alpha=1, raw=False, family="DejaVu Serif", **kw):
    if alpha <= 0: return
    if not raw:
        y = 0.27 + 0.70 * y; size = size * 0.9
    fig.text(x, y, s, fontsize=size, color=color, alpha=float(np.clip(alpha, 0, 1)),
             family=family, **kw)

def phase_dial(t, a):
    if a <= 0: return
    dax = fig.add_axes((0.89, 0.065, 0.07, 0.07 * 16 / 9))
    dax.set_xlim(-1.3, 1.3); dax.set_ylim(-1.3, 1.3); dax.set_aspect("equal"); dax.axis("off")
    dax.add_patch(Circle((0, 0), 1, fill=False, ec=DIM, lw=1.5, alpha=a))
    wt = winding(t)
    frac = (wt % 2) / 2 if wt < 1.999 or abs(wt - round(wt / 2) * 2) > 1e-3 else 0.0
    if frac > 0:
        dax.add_patch(Wedge((0, 0), 1, 90 - 360 * frac, 90, color=C_SHORT, alpha=0.55 * a))
    ang = np.pi / 2 - 2 * np.pi * frac
    dax.plot([0, np.cos(ang)], [0, np.sin(ang)], color=FG, lw=2.5, alpha=a)
    dax.plot([0], [0], "o", color=FG, ms=4, alpha=a)
    lab = "0" if wt < 1e-3 else (r"%d$\pi$" % round(wt) if abs(wt - round(wt)) < 1e-3 else r"%.2f$\pi$" % wt)
    dax.text(0, -1.28, "winding " + lab, ha="center", va="top", color=FG, fontsize=12,
             alpha=a, family="DejaVu Serif")

def frame(t):
    fig.clf(); fig.patch.set_facecolor(BG)
    global ax
    lax = fig.add_axes((0, 0, 1, 1)); lax.set_xlim(0, 1); lax.set_ylim(0, 1); lax.axis("off")
    lax.patch.set_alpha(0)
    ax = fig.add_axes((0.02, 0.265, 0.405, 0.72))
    ax.set_facecolor(BG); ax.set_aspect("equal"); ax.axis("off")
    lim = 1.75
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    X0 = 0.455   # text column

    # ---------------- title
    a = 1 - seg(t, 2.6, 3.5)
    if t < 3.5:
        txt(.5, .58, r"$\mathbb{O}\;\to\;G_2\;\to\;F_4$", 54, ha="center", alpha=a, raw=True)
        txt(.5, .47, "the exceptional chain, read as root diagrams", 22, DIM, ha="center", alpha=a, raw=True)
        txt(.5, .40, r"$\bar\theta=\theta_{\rm QCD}+\arg\det(M_uM_d)=0$", 20, DIM, ha="center", alpha=a, raw=True)
        return
    ledger(t, lax)

    in_3d = t < T["f4in"][0] + 1.5
    # ---------------- cube / fold / G2 (3D camera)
    if in_3d:
        a3 = 1 - seg(t, T["f4in"][0], T["f4in"][0] + 1.5)
        fold = seg(t, *T["fold"])
        spin = (1 - fold) * 0.35 * np.sin(0.6 * (t - 3.5))
        R = cam(fold) @ Rotation.from_rotvec(spin * n).as_matrix()
        grow = seg(t, T["cube"][0], T["cube"][0] + 1.5)
        S = 1.05 * grow
        pts = {b: np.array(proj3(R, cube[b] * S, S)) for b in bits}
        ea = a3 * (1 - 0.75 * seg(t, T["g2"][0], T["g2"][0] + 2))
        for (p, q) in edges:
            ax.plot(*zip(pts[p], pts[q]), color=DIM, lw=1.2, alpha=0.7 * ea)
        # Fano lines (triples xor 0) through e7 = 111 highlighted during fold
        la = seg(t, T["cube"][0] + 3, T["cube"][0] + 4.5) * (1 - seg(t, T["g2"][0], T["g2"][0] + 1.5)) * a3
        for b in bits:
            if b in [(1, 1, 1), (0, 0, 0)] or sum(b) != 1: continue
            nb = tuple(1 - x for x in b)
            # Fano line {b, b-bar, e7}: drawn as its triangle through vertex 111
            tri = [pts[b], pts[nb], pts[(1, 1, 1)], pts[b]]
            ax.plot([p_[0] for p_ in tri], [p_[1] for p_ in tri], color="#cdb8ff", lw=1.6, ls="--",
                    alpha=0.8 * la)
        # 1/sqrt2: long root e1-e2 vs cube axis e1
        ra = seg(t, T["cube"][0] + 1.8, T["cube"][0] + 3) * (1 - seg(t, T["fold"][0] + 1, T["fold"][0] + 2.5))
        if ra > 0:
            o = pts[(0, 1, 0)]
            e1 = np.array(proj3(R, (cube[(1, 1, 0)] - cube[(0, 1, 0)]) * S, 0))
            lr = pts[(1, 0, 0)] - o
            ax.annotate("", xy=xy(o + e1), xytext=xy(o), arrowprops=dict(arrowstyle="->", color=FG, lw=2, alpha=ra))
            ax.annotate("", xy=xy(o + lr), xytext=xy(o), arrowprops=dict(arrowstyle="->", color=C_LONG, lw=2.6, alpha=ra))
            ax.text(*xy(o + e1 * 1.12), r"cube axis $\varepsilon_1$", color=FG, fontsize=13, alpha=ra)
            ax.text(*xy(o + lr * 0.55 + np.array([.05, -.12])), r"$\varepsilon_1-\varepsilon_2$", color=C_LONG, fontsize=13, alpha=ra)
        # long roots (face diagonals) during G2 stage
        ga = seg(t, T["g2"][0], T["g2"][0] + 2) * a3
        if ga > 0:
            for v in longroots3:
                p = np.array(proj3(R, v * S, 0)) * ga
                ax.annotate("", xy=p, xytext=(0, 0),
                            arrowprops=dict(arrowstyle="-", color=C_LONG, lw=1.4, alpha=0.5 * ga))
                ax.plot(*p, "o", color=C_LONG, ms=11, alpha=ga, zorder=5)
            hx = seg(t, T["g2"][0] + 2, T["g2"][0] + 4) * a3
            L2 = [np.array(proj3(R, v * S, 0)) for v in longroots3]
            ang = [np.arctan2(p[1], p[0]) for p in L2]
            order = [L2[i] for i in np.argsort(ang)]
            for tri in (order[0::2], order[1::2]):
                for i in range(3):
                    p, q = tri[i], tri[(i + 1) % 3]
                    ax.plot([p[0], p[0] + (q[0] - p[0]) * hx], [p[1], p[1] + (q[1] - p[1]) * hx],
                            color=C_LONG, lw=1.6, alpha=0.8 * a3)
        cs = seg(t, 20.5, 21.5) * a3
        if cs > 0:
            for rr in (.07, .12):
                ax.add_patch(Circle((0, 0), rr, fill=False, ec=C_SPEC, lw=1.6, alpha=cs, zorder=7))
        # vertices
        for b in bits:
            v = vid[b]
            col = C_ORIG if v in (0, 7) else C_SHORT
            ax.plot(*pts[b], "o", color=col, ms=12 if v not in (0, 7) else 10,
                    alpha=grow * a3, zorder=6, mec=BG, mew=1.5)
            if v in (0, 7):
                off = np.array([.08, .07]) if v == 7 else np.array([-.22, -.13])
            else:
                off = pts[b] / (np.linalg.norm(pts[b]) + 1e-9) * 0.16 + np.array([-.05, -.04])
            ax.text(*xy(pts[b] + off), name[v] + "  " + "".join(map(str, b)) if fold < .5 else name[v],
                    color=col, fontsize=12, alpha=grow * a3, zorder=7)

        # ---- captions
        c1 = seg(t, T["cube"][0] + .5, T["cube"][0] + 1.5) * (1 - seg(t, T["fold"][0] - .5, T["fold"][0]))
        txt(X0, .86, r"$\mathbb{O}$", 40, alpha=c1)
        txt(X0, .78, r"basis $\{1,e_1,\dots,e_7\}$ = vertices of $\{0,1\}^3$", 18, alpha=c1)
        txt(X0, .73, r"Fano lines: triples with $a\oplus b\oplus c=0$", 18, DIM, alpha=c1)
        c1b = ra * c1
        txt(X0, .62, r"long root $\varepsilon_1-\varepsilon_2$ (cube coordinates; length $\sqrt{2}$), unit direction on axis $\varepsilon_1$:", 18, alpha=c1b)
        txt(X0, .555, r"$\cos 45^\circ = 1/\sqrt{2}$", 26, C_LONG, alpha=c1b)
        txt(X0 + .17, .56, r"$\rightarrow$ geometric channel ($D_{\rm IR}$)", 17, C_GEO, alpha=c1b)
        txt(X0, .50, r"the inverse of $\sqrt{2}$, a property of the algebra: read from the past cone,", 17, DIM, alpha=c1b)
        txt(X0, .465, r"where the integration of past impulse is forced", 17, DIM, alpha=c1b)
        c1c = la * c1
        txt(X0, .36, r"the three Fano lines through $e_7$ (dashed triangles)", 17, "#cdb8ff", alpha=c1c)
        txt(X0, .325, r"each joins $b$, its complement $\bar b$, and $e_7$", 17, "#cdb8ff", alpha=c1c)

        c2 = seg(t, T["fold"][0], T["fold"][0] + 1) * (1 - seg(t, T["g2"][0] - .4, T["g2"][0]))
        txt(X0, .86, r"$\mathbb{O}\to G_2$: project along the body diagonal", 22, alpha=c2)
        txt(X0, .78, r"$1$ and $e_7$ $\to$ origin", 18, alpha=c2)
        txt(X0, .735, r"$e_1,e_2,e_4$ (one bit) project to the weights of $\mathbf{3}$", 18, C_SHORT, alpha=c2)
        txt(X0, .69, r"$e_3,e_5,e_6$ (two bits) project to the weights of $\bar{\mathbf{3}}$", 18, C_SHORT, alpha=c2)
        txt(X0, .62, r"$|$short$|=\sqrt{2/3}$,  $\mathrm{Im}\,\mathbb{O}=\mathbf{1}\oplus\mathbf{3}\oplus\bar{\mathbf{3}}$", 18, alpha=c2)
        txt(X0, .57, r"$SU(3)_c=\mathrm{Stab}(e_7)\subset G_2$", 18, alpha=c2)

        c3 = seg(t, T["g2"][0], T["g2"][0] + 1) * a3
        txt(X0, .86, r"$G_2=\mathrm{Aut}(\mathbb{O})$,  dim 14", 30, alpha=c3)
        txt(X0, .78, r"long roots $\varepsilon_i-\varepsilon_j$: the 6 face diagonals $\perp$ body diagonal, $|\cdot|=\sqrt{2}$", 18, C_LONG, alpha=c3)
        txt(X0, .735, r"short roots = projected vertices, $|\cdot|=\sqrt{2/3}$", 18, C_SHORT, alpha=c3)
        txt(X0, .69, r"ratio $\sqrt{3}$; the hexagram", 18, alpha=c3)
        txt(X0, .62, r"$\mathbf{14}=\mathbf{8}\oplus\mathbf{3}\oplus\bar{\mathbf{3}}$   (long roots = $A_2$ = gluons)", 18, alpha=c3)
        txt(X0, .575, r"$\mathfrak{g}_2=\ker(c:\Lambda^2\mathrm{Im}\,\mathbb{O}\to\mathrm{Im}\,\mathbb{O})$,  $21=14+7$", 18, alpha=c3)
        txt(X0, .52, r"spectral: $1/14$ = average over $12$ roots $+\,2$ Cartan (rings)", 17, C_SPEC, alpha=cs)
        cm = seg(t, 23, 24) * a3
        txt(X0, .36, r"mixed: $1/14000=1/(14\,\ell^3)$, $\ell=3+7$;   $14\sqrt{2}/100$", 17, C_MIX, alpha=cm)
        c3b = seg(t, T["g2"][0] + 3, T["g2"][0] + 4) * a3
        txt(X0, .46, r"by the premises, $\theta_{\rm QCD}$ is read here: $0$", 22, C_SHORT, alpha=c3b)
        txt(X0, .415, r"$\varepsilon^{\mu\nu\rho\sigma}$ not present at $G_2$: no $G\wedge G$ term", 17, DIM, alpha=c3b)
        c4 = seg(t, T["step"][0], T["step"][0] + 1) * a3
        # the joke, on the hexagram frames
        cj = seg(t, T["g2"][0] + 4, T["g2"][0] + 5) * (1 - seg(t, T["f4in"][0] - .8, T["f4in"][0]))
        if cj > 0:
            GOLD = "#ffe39a"
            txt(X0, .225, "How do you like them apples, Johannes Stark?", 18, GOLD, alpha=cj, style="italic")
            txt(X0, .185, "L\u2019chaim.", 18, GOLD, alpha=cj, style="italic")
            fig.text(X0, 0.27 + 0.70 * .135, "\u05de\u05d9\u05e8 \u05d5\u05d5\u05e2\u05dc\u05df \u05d6\u05d9\u05d9 \u05d0\u05d9\u05d1\u05e2\u05e8\u05dc\u05e2\u05d1\u05df",
                     fontsize=18, color=GOLD, alpha=float(cj), family="DejaVu Sans")
            txt(X0, .095, "Mir veln zey iberlebn.", 17, GOLD, alpha=cj, style="italic")
            txt(X0, .058, "We will outlive them.", 17, FG, alpha=cj)
        txt(X0, .30, r"$G_2\to F_4$:  $+1\pi$, Hodge (orientation only, by the premises)", 20, alpha=c4)

    # ---------------- F4
    if t >= T["f4in"][0]:
        cod = seg(t, T["coda"][0], T["coda"][0] + 1.5)
        af = seg(t, T["f4in"][0], T["f4in"][0] + 2) * (1 - 0.65 * cod)
        p26 = seg(t, 34.5, 35.3) * (1 - seg(t, T["spread"][0], T["spread"][0] + 1))
        sp = seg(t, *T["spread"])
        P = Pt(sp)
        X = F4 @ P.T
        sc = 1.0 + (scale_end - 1.0) * sp
        X = X * sc
        # residual hexagram guide
        g = (1 - sp) * af
        L2 = sorted([np.array(proj3(R_end, v * 1.05, 0)) for v in longroots3], key=lambda p: np.arctan2(p[1], p[0]))
        for tri in (L2[0::2], L2[1::2]):
            for i in range(3):
                p, q = tri[i], tri[(i + 1) % 3]
                ax.plot([p[0], q[0]], [p[1], q[1]], color=C_LONG, lw=1.4, alpha=0.6 * g)
        X = X * 1.05
        ga2 = af * seg(t, T["f4in"][0] + 1, T["f4in"][0] + 3)
        if ga2 > 0:
            ax.add_collection(LineCollection([[X[i], X[j]] for i, j in EL], colors=C_LONG,
                                             linewidths=.8, alpha=.35 * ga2, zorder=2))
            ax.add_collection(LineCollection([[X[i], X[j]] for i, j in ES], colors="#a0a0c0",
                                             linewidths=.6, alpha=.28 * ga2, zorder=2))
        for x, kd in zip(X, kind):
            dimD = (1 - .75 * p26) if kd == "D4" else 1
            ax.plot(*x, "o", color=kcol[kd], ms=9 if kd == "D4" else 8, alpha=0.9 * af * dimD,
                    mec=BG, mew=1.0, zorder=6)
        # multiplicity badges at the hexagram stage
        mb = af * (1 - seg(t, T["spread"][0], T["spread"][0] + 1.2)) * (1 - seg(t, 34.5, 35.3))
        if p26 > 0:
            ax.text(.07, .07, r"$6+2$", color=C_GEO, fontsize=12, alpha=p26, zorder=8)
            for b in bits:
                if sum(b) in (1, 2):
                    pp = np.array(proj3(R_end, cube[b] * 1.05, 1.05))
                    ax.text(*xy(pp + np.array([.07, .07])), r"$\times3$", color=C_GEO, fontsize=12, alpha=p26, zorder=8)
        if mb > 0:
            for x0, m in [(np.zeros(2), 6)] + [(p, 1) for p in L2]:
                ax.text(*xy(x0 + np.array([.07, .07])), r"$\times%d$" % m, color=FG, fontsize=12, alpha=mb, zorder=8)
            sh = np.array([proj3(R_end, cube[b] * 1.05, 1.05) for b in bits if sum(b) in (1, 2)])
            for p in sh:
                ax.text(*xy(p + np.array([.07, .07])), r"$\times6$", color=FG, fontsize=12, alpha=mb, zorder=8)
        # outer rings in Coxeter plane
        ring = seg(t, T["spread"][1] - 1.5, T["spread"][1])
        if ring > 0:
            for r in sorted(set(np.round(np.linalg.norm(X, axis=1), 3))):
                ax.add_patch(Circle((0, 0), r, fill=False, ec=DIM, lw=.6, alpha=.35 * ring))

        c5 = seg(t, T["f4in"][0] + .5, T["f4in"][0] + 1.5) * (1 - cod)
        txt(X0, .86, r"$F_4$,  dim 52,  48 roots in $\mathbb{R}^4$", 30, alpha=c5)
        txt(X0, .78, r"long: $\pm\varepsilon_i\pm\varepsilon_j$  ($D_4$, 24)", 18, C_LONG, alpha=c5)
        txt(X0, .735, r"short: $\pm\varepsilon_i$  ($\mathbf{8}_v$)", 18, C_V, alpha=c5)
        txt(X0 + .17, .735, r"$\frac{1}{2}(\pm1,\pm1,\pm1,\pm1)$:  $\mathbf{8}_s$", 18, C_S, alpha=c5)
        txt(X0 + .345, .735, r"/  $\mathbf{8}_c$", 18, C_C, alpha=c5)
        txt(X0, .69, r"$52=28+8_v+8_s+8_c$: three octonions (triality)", 17, DIM, alpha=c5)
        c6 = c5 * (1 - seg(t, T["spread"][0] + .5, T["spread"][0] + 1.5))
        txt(X0, .60, r"projected onto the triality-fixed plane:", 18, alpha=c6)
        txt(X0, .555, r"every root lands on the $G_2$ hexagram", 18, alpha=c6)
        txt(X0, .51, r"long $\times1$,  short $\times6$,  origin $\times6$:  $6+36+6=48$", 18, alpha=c6)
        txt(X0, .44, r"$\mathbf{52}=(\mathbf{14},\mathbf{1})\oplus(\mathbf{7},\mathbf{5})\oplus(\mathbf{1},\mathbf{3})$  under $G_2\times SU(2)$", 18, alpha=c6)
        txt(X0, .37, r"$27=\dim\mathfrak{h}_3(\mathbb{O})=1+26$,   $F_4=\mathrm{Aut}\,\mathfrak{h}_3(\mathbb{O})$", 18, C_GEO, alpha=p26 * c6)
        txt(X0, .325, r"$\mathbf{26}=(\mathbf{7},\mathbf{3})\oplus(\mathbf{1},\mathbf{5})$: short roots $\times3$, origin $6+2$", 18, C_GEO, alpha=p26 * c6)
        txt(X0, .28, r"geometric channel: $27$ enters $D_{\rm IR}$", 17, DIM, alpha=p26 * c6)
        # the second joke: F4 projected is stacked hexagrams
        cl = seg(t, T["f4in"][0] + 2, T["f4in"][0] + 3) * c6
        if cl > 0:
            BUTTER = "#ffe39a"
            txt(X0, .185, "And for Philipp Lenard:", 18, BUTTER, alpha=cl, style="italic")
            txt(X0, .145, "every root of F\u2084 lands on a Star of David.", 18, BUTTER, alpha=cl, style="italic")
            txt(X0, .105, "Judensterne, stacked.", 18, BUTTER, alpha=cl, style="italic")
        c7 = seg(t, T["spread"][0] + 1.5, T["spread"][0] + 2.5) * (1 - cod)
        txt(X0, .60, r"rotate the plane in $\mathbb{R}^4$ to the Coxeter plane ($h=12$)", 18, alpha=c7)
        txt(X0, .555, r"$\mathbf{52}=(\mathbf{14},\mathbf{1})\oplus(\mathbf{7},\mathbf{5})\oplus(\mathbf{1},\mathbf{3})$", 18, alpha=c7)
        c8 = seg(t, T["hold"][0], T["hold"][0] + 1) * (1 - cod)
        txt(X0, .46, r"$\sqrt{2}$ again: now a root-to-root ratio", 20, C_LONG, alpha=c8)
        txt(X0, .415, r"$|\varepsilon_1-\varepsilon_2|/|\varepsilon_1|=\sqrt{2}$, angle $45^\circ$  ($B_2\subset F_4$)", 18, alpha=c8)
        txt(X0, .37, r"$G_2$: angle to the $\mathbb{O}$ axis.  $F_4$: a root angle", 17, DIM, alpha=c8)
        txt(X0, .28, r"next: $F_4\to E_6$,  $+2\pi$, tensor", 20, alpha=c8)
        txt(X0, .22, r"by the premises, $\theta_{\rm QCD}=0$ stays: fixed at $G_2$, carried forward", 18, C_SHORT, alpha=c8)

    if t >= T["coda"][0]:
        cc = seg(t, T["coda"][0] + .8, T["coda"][0] + 2)
        txt(X0, .87, "The three readouts", 30, alpha=cc)
        txt(X0, .80, r"$\alpha^{-1}(0)=133+4+1/D_{\rm IR}$", 19, alpha=cc)
        txt(X0, .755, r"$D_{\rm IR}=27+1/\sqrt{2}+1/14-1/(133\cdot61)$", 19, alpha=cc)
        txt(X0, .71, r"$=%.9f\ldots$     CODATA 2022: $137.035\,999\,177(21)$" % A0, 17, DIM, alpha=cc)
        txt(X0, .62, r"$\alpha^{-1}(M_Z)=128-1/14-1/14000$", 19, alpha=cc)
        txt(X0, .575, r"$=%.4f$     PDG 2025: $\hat\alpha^{(5)}(M_Z)^{-1}=127.930\pm0.008$ (MS-bar),  $%+.1f\sigma$"
            % (AMZ, (AMZ - 127.930) / 0.008), 17, DIM, alpha=cc)
        txt(X0, .485, r"$m_H=v\cdot28/55-14\sqrt{2}/100$,  $v=246.22$ GeV", 19, alpha=cc)
        txt(X0, .44, r"$=%.3f$ GeV     PDG 2024: $125.20\pm0.11$ GeV" % MH, 17, DIM, alpha=cc)
        cth = seg(t, 62, 63)
        txt(X0, .34, r"IR ($\mu\to0$): forward along the chain, residuals add", 18, alpha=cth)
        txt(X0, .295, r"EW ($\mu=M_Z$): back to $G_2$, residuals subtract", 18, alpha=cth)
        cz = seg(t, 65, 66)
        txt(X0, .2, r"by the premises, $\theta_{\rm QCD}=0$ stays: fixed at $G_2$, carried forward", 19, C_SHORT, alpha=cz)
        txt(X0, .155, r"$\bar\theta=0$,   $J_{\rm CKM}\neq0$   (Premises 1-4)", 19, C_SHORT, alpha=cz)

    phase_dial(t, seg(t, T["g2"][0] + 3, T["g2"][0] + 4))

# ---------------------------------------------------------------- narration
ORDER = ["title", "cube", "fold", "g2", "step", "f4in", "spread", "hold", "coda"]
NARR = dict(
title="O, to G two, to F four. The exceptional chain, read as root diagrams.",
cube="Start with the octonions. Their eight basis units sit at the corners of a cube, each labelled by three bits, "
     "and a Fano line is any three units whose bits cancel when combined. "
     "Take a long root: the step from the tip of one cube axis to the tip of another. "
     "Its length is the square root of two, and it makes a forty five degree angle with the axis it points toward. "
     "So its unit direction, projected onto that axis, has length one over the square root of two: the inverse of the square root of two. "
     "It is a property of the algebra, read from the past cone, where the integration of past impulse is forced. "
     "This term enters the geometric channel. "
     "Each Fano line through e seven joins a unit, its complement, and e seven.",
fold="Now project the cube along its body diagonal. The real unit and e seven both land on the origin. "
     "The three one-bit units project onto the weights of the colour triplet, and the three two-bit units onto the anti-triplet. "
     "These six points are the short roots of G two. The stabiliser of e seven is S U three: the colour group.",
g2="Add the long roots. They are the six face diagonals perpendicular to the body diagonal, "
   "longer than the short roots by the square root of three, and together they draw the hexagram. "
   "G two is the automorphism group of the octonions. "
   "Its fourteen dimensions are the gluon octet, plus a triplet and an anti-triplet. "
   "Averaging over its twelve roots and two Cartan generators gives one fourteenth: the spectral channel. "
   "Two mixed residuals are built here too: one part in fourteen thousand, and fourteen times the square root of two, divided by one hundred. "
   "By the premises, the strong CP angle, theta, is read at this rung, and it reads zero, because the volume form the theta term needs is not present yet.",
step="The step from G two to F four winds by pi: half a turn. By the premises, it is a Hodge step, and it supplies orientation only.",
f4in="F four has fifty two dimensions, and forty eight roots in four dimensions. The long roots form D four. "
     "The short roots are three copies of eight: the vector and the two spinors, three octonions related by triality. "
     "Projected onto the triality-fixed plane, every root lands on the G two hexagram: "
     "one on each of the six tips, six on each of the six inner points, and six at the centre. "
     "That is six, plus thirty six, plus six: all forty eight. "
     "Under G two and S U two together, the fifty two dimensions split into fourteen, five copies of seven, and three. "
     "The short roots, together with two Cartan zeros, give the twenty six of the exceptional Jordan algebra. "
     "Add the identity, and that is twenty seven: the geometric term in D I R.",
spread="Now rotate the projection plane in four dimensions, onto the Coxeter plane of F four. "
       "The hexagram opens into twelve-fold symmetry, and the grid lines are the edges of two twenty-four-cells.",
hold="The square root of two appears again, now as the length ratio of the long and short roots of F four, "
     "which meet at forty five degrees. "
     "The next step, F four to E six, winds by two pi: a full turn.",
coda="The three readouts follow the chain. The inverse fine-structure constant at zero energy runs forward along it, "
     "and its residuals add: one hundred thirty three, plus four, plus one over D I R. "
     "That gives one hundred thirty seven point zero three six, and the full digits on screen agree with the measured value within its uncertainty. "
     "At the Z mass the path runs backward, from E eight to G two, and the residuals subtract: "
     "one hundred twenty eight, minus one fourteenth, minus one part in fourteen thousand. "
     "That gives about one hundred twenty seven point nine three, within a fifth of a standard deviation of the measured value. "
     "The Higgs mass is read at the coset of E seven by E six: the electroweak scale times twenty eight fifty-fifths, "
     "with a G two residual subtracted. "
     "That gives one hundred twenty five point one five giga electron volts, within half a standard deviation of the measured value. "
     "By the premises, the strong CP angle stays zero, fixed at G two and carried forward. "
     "With the quark masses as static positive readings, the physical angle, theta bar, is zero, and the quark mixing phase survives.",
)
import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from ipa_tts import MASTER_AF, MASTER_AUDIO, Narrator  # noqa: E402
PIPER_VOICE = _os.environ.get("PIPER_VOICE", "")   # path to a Piper .onnx voice (required for audio)
SR = 22050                                          # Piper "high" voices
IPA_SCRIPT = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "NARRATION_IPA.md")
SECTION_NAMES = {"title": "Title", "cube": "The cube and the octonions", "fold": "Projection to G2",
                 "g2": "G2", "step": "The step to F4", "f4in": "F4 arrives", "spread": "F4 spread out",
                 "hold": "The three readouts", "coda": "Coda"}

# spoken form -> caption form (applied in order)
CAPTION_SUBS = [
    ("one hundred thirty seven point zero three six", "137.036"),
    ("one hundred twenty seven point nine three", "127.93"),
    ("one hundred twenty five point one five giga electron volts", "125.15 GeV"),
    ("one hundred twenty eight, minus one fourteenth, minus one part in fourteen thousand", "128 \u2212 1/14 \u2212 1/14000"),
    ("fourteen times the square root of two, divided by one hundred", "14\u221a2/100"),
    ("one over the square root of two", "1/\u221a2"), ("the square root of three", "\u221a3"),
    ("the square root of two", "\u221a2"), ("The square root of two", "\u221a2"),
    ("one part in fourteen thousand", "1/14000"), ("one fourteenth", "1/14"),
    ("twenty eight fifty-fifths", "28/55"), ("by two pi", "by 2\u03c0"), ("by pi", "by \u03c0"),
    ("six, plus thirty six, plus six: all forty eight", "6 + 36 + 6 = 48"),
    ("forty five degree angle", "45\u00b0 angle"), ("theta bar", "\u03b8\u0304"), ("theta,", "\u03b8,"),
    ("O, to G two, to F four.", "O \u2192 G\u2082 \u2192 F\u2084."),
    ("Le-khah-yim", "L\u2019chaim"), ("Meer velln zay eeber-lebn", "Mir veln zey iberlebn"),
    ("one hundred thirty three, plus four, plus one over D I R", "133 + 4 + 1/D(IR)"),
    ("one thirty seven point zero three five nine nine nine one seven eight", "137.035999178"),
    ("one twenty seven point nine two eight five", "127.9285"),
    ("one twenty five point one five", "125.15"),
    ("Six, plus thirty six, plus six", "6 + 36 + 6"),
    ("fifty two splits as fourteen, plus five sevens, plus three", "52 splits as 14 + 5\u00b77 + 3"),
    ("one over fourteen thousand", "1/14000"),
    ("fourteen root two over one hundred", "14\u221a2/100"),
    ("one over fourteen", "1/14"), ("one over root two", "1/\u221a2"),
    ("epsilon one minus epsilon two", "\u03b5\u2081 \u2212 \u03b5\u2082"),
    ("Root two", "\u221a2"), ("root two", "\u221a2"), ("root three", "\u221a3"),
    ("E seven over E six", "E\u2087/E\u2086"), ("G two times S U two", "G\u2082 \u00d7 SU(2)"),
    ("Theta Q C D", "\u03b8(QCD)"), ("theta Q C D", "\u03b8(QCD)"), ("Theta bar", "\u03b8\u0304"), ("theta bar", "\u03b8\u0304"), ("C K M", "CKM"),
    ("D I R", "D(IR)"), ("G E V", "GeV"), ("S U three", "SU(3)"), ("S U two", "SU(2)"),
    ("G two", "G\u2082"), ("F four", "F\u2084"), ("E six", "E\u2086"), ("E seven", "E\u2087"),
    ("E eight", "E\u2088"), ("D four", "D\u2084"), ("e seven", "e\u2087"),
    ("fifty two dimensions", "52 dimensions"), ("forty eight roots", "48 roots"),
    ("fourteen dimensions", "14 dimensions"), ("twelve roots and two Cartan", "12 roots and 2 Cartan"),
    ("three copies of eight", "3 copies of 8"), ("eight basis units", "8 basis units"),
    ("twenty six", "26"), ("twenty seven", "27"), ("forty five degrees", "45\u00b0"),
    ("one pi", "1\u03c0"), ("two pi", "2\u03c0"), ("twelve-fold", "12-fold"),
    ("twenty-four-cells", "24-cells"), ("four dimensions", "4 dimensions"),
]


def caption_text(spoken):
    for a, b in CAPTION_SUBS:
        spoken = spoken.replace(a, b)
    return spoken

def split_sentences(text):
    return [x for x in re.split(r"(?<=[.?!])\s+", text.strip()) if x]

def chunk(text, limit=110):
    words, out, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > limit:
            out.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur: out.append(cur)
    return out


GAP = 0.3   # seconds between sentences

def build_narration(tmpdir):
    """Each sentence is synthesized separately, so caption cues match the audio exactly."""
    import wave, os
    clips, cues_rel = {}, {}
    narrator = Narrator(__import__("pathlib").Path(IPA_SCRIPT), "O to G2 to F4")
    assert narrator.sample_rate == SR, narrator.sample_rate
    for k in ORDER:
        parts, rel, pos = [], [], 0.0
        for n, sent in enumerate(split_sentences(NARR[k])):
            a = narrator.synth(sent, SECTION_NAMES[k])
            d = len(a) / SR
            pieces = chunk(caption_text(sent))
            tot = sum(len(x) for x in pieces); t0 = pos
            for x in pieces:
                t1 = t0 + d * len(x) / tot
                rel.append((t0, t1, x)); t0 = t1
            parts += [a, np.zeros(int(GAP * SR), np.int16)]
            pos += d + GAP
        clips[k] = np.concatenate(parts); cues_rel[k] = rel
    narrator.save()
    tv = 0.0; knots = [(0.0, 0.0)]; starts_v = []
    for k in ORDER:
        a, b = T[k]
        L = max(b - a, len(clips[k]) / SR + 1.0)
        starts_v.append(tv + 0.4)
        tv += L; knots.append((tv, b))
    audio = np.zeros(int((tv + 1) * SR), np.float32)
    cues = []
    for k, st in zip(ORDER, starts_v):
        i = int(st * SR); audio[i:i + len(clips[k])] += clips[k] / 32768.0
        cues += [(st + t0, st + t1, x) for t0, t1, x in cues_rel[k]]
    audio = (np.clip(audio / max(1e-9, np.abs(audio).max()) * 0.9, -1, 1) * 32767).astype(np.int16)
    wav = os.path.join(tmpdir, "narration.wav")
    w = wave.open(wav, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(audio.tobytes()); w.close()
    return wav, knots, tv, cues

def write_srt(cues, path):
    def ts(x):
        h, r = divmod(x, 3600); m, r = divmod(r, 60)
        return "%02d:%02d:%06.3f" % (h, m, r)
    with open(path, "w", encoding="utf-8") as f:
        for n, (a, b, x) in enumerate(cues, 1):
            f.write(f"{n}\n{ts(a).replace('.', ',')} --> {ts(b).replace('.', ',')}\n{x}\n\n")

CAP_H = 120   # caption band below the picture

def main():
    import tempfile, os
    tmp = tempfile.mkdtemp()
    wav, knots, total, cues = build_narration(tmp)
    srt = os.path.splitext(OUT)[0] + ".srt"
    write_srt(cues, srt)
    kv, ks = np.array(knots).T
    warp = lambda tau: float(np.interp(tau, kv, ks))
    silent = os.path.join(tmp, "silent.mp4")
    nfr = int(total * FPS)
    print("duration", total, flush=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "20", silent], stdin=subprocess.PIPE)
    assert ff.stdin is not None
    canvas = fig.canvas
    assert isinstance(canvas, FigureCanvasAgg)
    for i in range(nfr):
        frame(warp(i / FPS))
        canvas.draw()
        ff.stdin.write(canvas.buffer_rgba().tobytes())
        if i % 150 == 0: print(i, "/", nfr, flush=True)
    ff.stdin.close(); ff.wait()
    # captions are burned in (always on), in a band below the picture
    style = ("FontName=DejaVu Sans,FontSize=9,PrimaryColour=&H00F0E8E8,OutlineColour=&H00000000,"
             "BorderStyle=1,Outline=0.6,Shadow=0,Alignment=2,MarginV=6,MarginL=20,MarginR=20")
    vf = (f"pad={W}:{H + CAP_H}:0:0:color=0x07070d,"
          f"subtitles={srt}:force_style='{style}'")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", wav, "-vf", vf,
                    "-af", MASTER_AF, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    *MASTER_AUDIO, "-shortest", OUT], check=True)

if __name__ == "__main__":
    if len(sys.argv) > 2:   # still frames: render_chain.py out.png t
        frame(float(sys.argv[2])); fig.savefig(sys.argv[1], facecolor=BG); sys.exit()
    main()
