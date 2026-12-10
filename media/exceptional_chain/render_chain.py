"""O -> G2 -> F4: root-diagram animation.

O   : octonion basis = vertices of {0,1}^3 (Fano lines = triples a^b^c = 0).
O->G2: project the cube along its body diagonal. 000 (=1) and 111 (=e7) go to 0,
       one-bit vertices -> weights of 3, two-bit vertices -> weights of 3bar
       (the six short roots, |.| = sqrt(2/3)). Long roots e_i - e_j (|.| = sqrt2)
       are the cube's face diagonals. Long root e1-e2 vs cube axis e1: cos = 1/sqrt2.
G2->F4: the 48 F4 roots projected onto the triality-fixed plane of D4 land on the
       hexagram (long x1, short x6, origin x6); the projection plane is then
       rotated in R^4 onto the F4 Coxeter plane.
"""
import itertools, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge, FancyArrowPatch
from scipy.spatial.transform import Rotation, Slerp
from scipy.linalg import logm, expm

W, H, DPI, FPS = 1920, 1080, 120, 30
OUT = sys.argv[1] if len(sys.argv) > 1 else "o_g2_f4.mp4"

BG = "#07070d"; FG = "#e8e8f0"; DIM = "#7a7a90"
C_LONG = "#4c7dff"; C_SHORT = "#ff3b4e"; C_ORIG = "#ffffff"
C_V, C_S, C_C = "#ff3b4e", "#ffb02e", "#2ee59d"   # 8v, 8s, 8c

def ease(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def seg(t, a, b):
    return ease((t - a) / (b - a))

# ---------------------------------------------------------------- O / G2 (3D)
bits = list(itertools.product((0, 1), repeat=3))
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
F4, kind = [], []
for i, j in itertools.combinations(range(4), 2):
    for si in (1, -1):
        for sj in (1, -1):
            v = np.zeros(4); v[i] = si; v[j] = sj; F4.append(v); kind.append("D4")
for i in range(4):
    for s in (1, -1):
        v = np.zeros(4); v[i] = s; F4.append(v); kind.append("8v")
for s in itertools.product((.5, -.5), repeat=4):
    F4.append(np.array(s)); kind.append("8s" if sum(x < 0 for x in s) % 2 == 0 else "8c")
F4 = np.array(F4)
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
X_end = F4 @ P1.T
scale_end = 1.0 / np.max(np.linalg.norm(X_end, axis=1)) * np.sqrt(2)

# ---------------------------------------------------------------- timeline (s)
T = dict(title=(0, 3.5), cube=(3.5, 11), fold=(11, 18), g2=(18, 26),
         step=(26, 30), f4in=(30, 35), spread=(35, 44), hold=(44, 52))
DUR = 52

fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
ax = fig.add_axes([0.04, 0.03, 0.56 * 1080 / 1920 * 1.75, 0.94])
ax.set_aspect("equal")

def txt(x, y, s, size=17, color=FG, alpha=1, **kw):
    fig.text(x, y, s, fontsize=size, color=color, alpha=float(np.clip(alpha, 0, 1)),
             family="DejaVu Serif", **kw)

def phase_dial(t, a):
    if a <= 0: return
    dax = fig.add_axes([0.012, 0.035, 0.085, 0.085 * 16 / 9])
    dax.set_xlim(-1.3, 1.3); dax.set_ylim(-1.3, 1.3); dax.set_aspect("equal"); dax.axis("off")
    dax.add_patch(Circle((0, 0), 1, fill=False, ec=DIM, lw=1.5, alpha=a))
    frac = seg(t, *T["step"]) * 0.5           # 1 pi = half a turn
    if frac > 0:
        dax.add_patch(Wedge((0, 0), 1, 90 - 360 * frac, 90, color=C_SHORT, alpha=0.55 * a))
    ang = np.pi / 2 - 2 * np.pi * frac
    dax.plot([0, np.cos(ang)], [0, np.sin(ang)], color=FG, lw=2.5, alpha=a)
    dax.plot([0], [0], "o", color=FG, ms=4, alpha=a)
    lab = "0" if frac == 0 else (r"1$\pi$" if frac >= .499 else r"%.2f$\pi$" % (2 * frac))
    dax.text(0, -1.28, "winding " + lab, ha="center", va="top", color=FG, fontsize=13,
             alpha=a, family="DejaVu Serif")

def frame(t):
    fig.clf(); fig.patch.set_facecolor(BG)
    global ax
    ax = fig.add_axes([0.02, 0.02, 0.96 * 1080 / 1920, 0.96])
    ax.set_facecolor(BG); ax.set_aspect("equal"); ax.axis("off")
    lim = 1.75
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    X0 = 0.585   # text column

    # ---------------- title
    a = 1 - seg(t, 2.6, 3.5)
    if t < 3.5:
        txt(.5, .58, r"$\mathbb{O}\;\to\;G_2\;\to\;F_4$", 54, ha="center", alpha=a)
        txt(.5, .47, "the exceptional chain, read as root diagrams", 22, DIM, ha="center", alpha=a)
        txt(.5, .40, r"$\bar\theta=\theta_{\rm QCD}+\arg\det(M_uM_d)=0$", 20, DIM, ha="center", alpha=a)
        return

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
            ax.plot(*zip(pts[b], pts[nb]), color="#c77dff", lw=1.6, ls="--", alpha=0.8 * la)
        # 1/sqrt2: long root e1-e2 vs cube axis e1
        ra = seg(t, T["cube"][0] + 1.8, T["cube"][0] + 3) * (1 - seg(t, T["fold"][0] + 1, T["fold"][0] + 2.5))
        if ra > 0:
            o = pts[(0, 1, 0)]
            e1 = np.array(proj3(R, (cube[(1, 1, 0)] - cube[(0, 1, 0)]) * S, 0))
            lr = pts[(1, 0, 0)] - o
            ax.annotate("", xy=o + e1, xytext=o, arrowprops=dict(arrowstyle="->", color=FG, lw=2, alpha=ra))
            ax.annotate("", xy=o + lr, xytext=o, arrowprops=dict(arrowstyle="->", color=C_LONG, lw=2.6, alpha=ra))
            ax.text(*(o + e1 * 1.12), r"$\varepsilon_1$ axis", color=FG, fontsize=13, alpha=ra)
            ax.text(*(o + lr * 0.55 + np.array([.05, -.12])), r"$\varepsilon_1-\varepsilon_2$", color=C_LONG, fontsize=13, alpha=ra)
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
            ax.text(*(pts[b] + off), name[v] + "  " + "".join(map(str, b)) if fold < .5 else name[v],
                    color=col, fontsize=12, alpha=grow * a3, zorder=7)

        # ---- captions
        c1 = seg(t, T["cube"][0] + .5, T["cube"][0] + 1.5) * (1 - seg(t, T["fold"][0] - .5, T["fold"][0]))
        txt(X0, .86, r"$\mathbb{O}$", 40, alpha=c1)
        txt(X0, .78, r"basis $\{1,e_1,\dots,e_7\}$ = vertices of $\{0,1\}^3$", 18, alpha=c1)
        txt(X0, .73, r"Fano lines: triples with $a\oplus b\oplus c=0$", 18, DIM, alpha=c1)
        c1b = ra * c1
        txt(X0, .62, r"long root $\varepsilon_1-\varepsilon_2$ (length $\sqrt{2}$) against the cube axis $\varepsilon_1$:", 18, alpha=c1b)
        txt(X0, .555, r"$\cos 45^\circ = 1/\sqrt{2}$", 26, C_LONG, alpha=c1b)
        txt(X0, .50, r"the inverse of $\sqrt{2}$: read from the past cone,", 17, DIM, alpha=c1b)
        txt(X0, .465, r"where the integration of past impulse is forced", 17, DIM, alpha=c1b)
        c1c = la * c1
        txt(X0, .36, r"the three Fano lines through $e_7$ (dashed)", 17, "#c77dff", alpha=c1c)
        txt(X0, .325, r"pair each unit with its complement: $b \leftrightarrow \bar b$", 17, "#c77dff", alpha=c1c)

        c2 = seg(t, T["fold"][0], T["fold"][0] + 1) * (1 - seg(t, T["g2"][0] - .4, T["g2"][0]))
        txt(X0, .86, r"$\mathbb{O}\to G_2$: project along the body diagonal", 22, alpha=c2)
        txt(X0, .78, r"$1$ and $e_7$ $\to$ origin", 18, alpha=c2)
        txt(X0, .735, r"$e_1,e_2,e_4$ (one bit) $\to$ weights of $\mathbf{3}$", 18, C_SHORT, alpha=c2)
        txt(X0, .69, r"$e_3,e_5,e_6$ (two bits) $\to$ weights of $\bar{\mathbf{3}}$", 18, C_SHORT, alpha=c2)
        txt(X0, .62, r"$|$short$|=\sqrt{2/3}$,  $\mathrm{Im}\,\mathbb{O}=\mathbf{1}\oplus\mathbf{3}\oplus\bar{\mathbf{3}}$", 18, alpha=c2)
        txt(X0, .57, r"$SU(3)_c=\mathrm{Stab}(e_7)\subset G_2$", 18, alpha=c2)

        c3 = seg(t, T["g2"][0], T["g2"][0] + 1) * a3
        txt(X0, .86, r"$G_2=\mathrm{Aut}(\mathbb{O})$,  dim 14", 30, alpha=c3)
        txt(X0, .78, r"long roots $\varepsilon_i-\varepsilon_j$ = cube face diagonals, $|\cdot|=\sqrt{2}$", 18, C_LONG, alpha=c3)
        txt(X0, .735, r"short roots = projected vertices, $|\cdot|=\sqrt{2/3}$", 18, C_SHORT, alpha=c3)
        txt(X0, .69, r"ratio $\sqrt{3}$; the hexagram", 18, alpha=c3)
        txt(X0, .62, r"$\mathbf{14}=\mathbf{8}\oplus\mathbf{3}\oplus\bar{\mathbf{3}}$   (long roots = $A_2$ = gluons)", 18, alpha=c3)
        txt(X0, .575, r"$\mathfrak{g}_2=\ker(c:\Lambda^2\mathrm{Im}\,\mathbb{O}\to\mathrm{Im}\,\mathbb{O})$,  $21=14+7$", 18, alpha=c3)
        c3b = seg(t, T["g2"][0] + 3, T["g2"][0] + 4) * a3
        txt(X0, .46, r"$\theta_{\rm QCD}$ is read here: $0$", 22, C_SHORT, alpha=c3b)
        txt(X0, .415, r"$\varepsilon^{\mu\nu\rho\sigma}$ not present at $G_2$: no $G\wedge G$ term", 17, DIM, alpha=c3b)
        c4 = seg(t, T["step"][0], T["step"][0] + 1) * a3
        # the joke, on the hexagram frames
        cj = seg(t, T["g2"][0] + 4, T["g2"][0] + 5) * (1 - seg(t, T["f4in"][0] - .8, T["f4in"][0]))
        if cj > 0:
            GOLD = "#ffd166"
            txt(X0, .225, "How do you like them apples, Johannes Stark?", 18, GOLD, alpha=cj, style="italic")
            txt(X0, .185, "L\u2019chaim.", 18, GOLD, alpha=cj, style="italic")
            fig.text(X0, .135, "\u05de\u05d9\u05e8 \u05d5\u05d5\u05e2\u05dc\u05df \u05d6\u05d9\u05d9 \u05d0\u05d9\u05d1\u05e2\u05e8\u05dc\u05e2\u05d1\u05df",
                     fontsize=20, color=GOLD, alpha=float(cj), family="DejaVu Sans")
            txt(X0, .095, "Mir veln zey iberlebn.", 17, GOLD, alpha=cj, style="italic")
            txt(X0, .058, "We will outlive them.", 17, FG, alpha=cj)
        txt(X0, .30, r"$G_2\to F_4$:  $+1\pi$, Hodge (orientation only)", 20, alpha=c4)

    # ---------------- F4
    if t >= T["f4in"][0]:
        af = seg(t, T["f4in"][0], T["f4in"][0] + 2)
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
        for x, kd in zip(X, kind):
            ax.plot(*x, "o", color=kcol[kd], ms=9 if kd == "D4" else 8, alpha=0.9 * af,
                    mec=BG, mew=1.0, zorder=6)
        # multiplicity badges at the hexagram stage
        mb = af * (1 - seg(t, T["spread"][0], T["spread"][0] + 1.2))
        if mb > 0:
            for x0, m in [(np.zeros(2), 6)] + [(p, 1) for p in L2]:
                ax.text(*(x0 + np.array([.07, .07])), r"$\times%d$" % m, color=FG, fontsize=12, alpha=mb, zorder=8)
            sh = np.array([proj3(R_end, cube[b] * 1.05, 1.05) for b in bits if sum(b) in (1, 2)])
            for p in sh:
                ax.text(*(p + np.array([.07, .07])), r"$\times6$", color=FG, fontsize=12, alpha=mb, zorder=8)
        # outer rings in Coxeter plane
        ring = seg(t, T["spread"][1] - 1.5, T["spread"][1])
        if ring > 0:
            for r in sorted(set(np.round(np.linalg.norm(X, axis=1), 3))):
                ax.add_patch(Circle((0, 0), r, fill=False, ec=DIM, lw=.6, alpha=.35 * ring))

        c5 = seg(t, T["f4in"][0] + .5, T["f4in"][0] + 1.5)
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
        c7 = seg(t, T["spread"][0] + 1.5, T["spread"][0] + 2.5)
        txt(X0, .60, r"rotate the plane in $\mathbb{R}^4$ to the Coxeter plane ($h=12$)", 18, alpha=c7)
        txt(X0, .555, r"$\mathbf{52}=(\mathbf{14},\mathbf{1})\oplus(\mathbf{7},\mathbf{5})\oplus(\mathbf{1},\mathbf{3})$", 18, alpha=c7)
        c8 = seg(t, T["hold"][0], T["hold"][0] + 1)
        txt(X0, .46, r"$\sqrt{2}$ again: now a root-to-root ratio", 20, C_LONG, alpha=c8)
        txt(X0, .415, r"$|\varepsilon_1-\varepsilon_2|/|\varepsilon_1|=\sqrt{2}$, angle $45^\circ$  ($B_2\subset F_4$)", 18, alpha=c8)
        txt(X0, .37, r"$G_2$: angle to the $\mathbb{O}$ axis.  $F_4$: a root angle", 17, DIM, alpha=c8)
        txt(X0, .28, r"next: $F_4\to E_6$,  $+2\pi$, tensor", 20, alpha=c8)
        txt(X0, .22, r"$\theta_{\rm QCD}=0$ stays: fixed at $G_2$, carried forward", 18, C_SHORT, alpha=c8)

    phase_dial(t, seg(t, T["g2"][0] + 3, T["g2"][0] + 4))

def main():
    nfr = int(DUR * FPS)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "20", OUT], stdin=subprocess.PIPE)
    for i in range(nfr):
        frame(i / FPS)
        fig.canvas.draw()
        ff.stdin.write(fig.canvas.buffer_rgba().tobytes())
        if i % 150 == 0: print(i, "/", nfr, flush=True)
    ff.stdin.close(); ff.wait()

if __name__ == "__main__":
    if len(sys.argv) > 2:   # still frames: render_chain.py out.png t
        frame(float(sys.argv[2])); fig.savefig(sys.argv[1], facecolor=BG); sys.exit()
    main()
