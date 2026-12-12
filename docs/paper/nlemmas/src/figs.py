import itertools, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.linalg import expm
from scipy.stats import unitary_group, special_ortho_group

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#eeeeee", "grid.linewidth": 0.6, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "savefig.dpi": 200,
})
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------- matrices ----------
def draw_matrix(ax, M, title, fmt="{:g}", hl=None):
    M = np.asarray(M); n, m = M.shape
    ax.set_xlim(-0.6, m - 0.4); ax.set_ylim(n - 0.4, -0.6); ax.axis("off")
    for i in range(n):
        for j in range(m):
            v = M[i, j]
            s = v if isinstance(v, str) else fmt.format(v)
            col = ORANGE if (hl is not None and hl(i, j, v)) else INK
            ax.text(j, i, s, ha="center", va="center", fontsize=9.5, color=col, family="DejaVu Sans Mono")
    for x, d in ((-0.55, 1), (m - 0.45, -1)):
        ax.plot([x + 0.12 * d, x, x, x + 0.12 * d], [-0.5, -0.5, n - 0.5, n - 0.5], color=INK, lw=1)
    ax.set_title(title, fontsize=9, color=INK, pad=4)

# S3 permutation matrices
perms = list(itertools.permutations(range(3)))
names = ["id", "(23)", "(12)", "(123)", "(132)", "(13)"]
fig, axs = plt.subplots(1, 6, figsize=(9, 1.5))
for ax, p, nm in zip(axs, perms, names):
    P = np.zeros((3, 3), int); P[list(p), list(range(3))] = 1  # (P_π)_{π(j), j} = 1
    draw_matrix(ax, P, nm)
save(fig, "m_s3")

# Gell-Mann
l = np.zeros((8, 3, 3), complex)
l[0][0,1]=l[0][1,0]=1; l[1][0,1]=-1j; l[1][1,0]=1j; l[2][0,0]=1; l[2][1,1]=-1
l[3][0,2]=l[3][2,0]=1; l[4][0,2]=-1j; l[4][2,0]=1j; l[5][1,2]=l[5][2,1]=1
l[6][1,2]=-1j; l[6][2,1]=1j; l[7]=np.diag([1,1,-2])/np.sqrt(3)
def cstr(z):
    z = complex(np.round(z, 3))
    if abs(z) < 1e-9: return "0"
    if abs(z.imag) < 1e-9: return f"{z.real:g}" if z.real not in (1/np.sqrt(3),) else "1/√3"
    return ("i" if z.imag > 0 else "-i") if abs(abs(z.imag) - 1) < 1e-9 else f"{z.imag:g}i"
fig, axs = plt.subplots(2, 4, figsize=(8, 3.2))
tags = ["S↔D mix", "S↔D mix", "diagonal (phase)", "S↔H mix", "S↔H mix", "D↔H mix", "D↔H mix", "diagonal (phase)"]
for k, ax in enumerate(axs.flat):
    if k == 7:
        S = np.array([["1", "0", "0"], ["0", "1", "0"], ["0", "0", "-2"]], object)
        draw_matrix(ax, S, f"√3·λ{k+1}  [{tags[k]}]")
    else:
        S = np.vectorize(cstr, otypes=[object])(l[k])
        draw_matrix(ax, S, f"λ{k+1}  [{tags[k]}]")
save(fig, "m_gellmann")

# Markov generator and forward/backward flows (same seed as the test)
rng = np.random.default_rng(0)
Q = rng.random((3, 3)); np.fill_diagonal(Q, 0); Q -= np.diag(Q.sum(0))
fwd, bwd = expm(0.5 * Q), expm(-0.5 * Q)
fig, axs = plt.subplots(1, 3, figsize=(8, 1.6))
draw_matrix(axs[0], Q, "generator Q", "{:.3f}")
draw_matrix(axs[1], fwd, "exp(+0.5Q): stochastic", "{:.3f}")
draw_matrix(axs[2], bwd, "exp(−0.5Q): negative entry", "{:.3f}", hl=lambda i, j, v: v < 0)
save(fig, "m_markov")
np.save(f"{OUT}/markov.npy", np.stack([Q, fwd, bwd]))

# Resolving flip in B3 (not in the stabiliser): x -> x + e1 mod 2, as affine map on (x,1)
F = np.array([[-1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
fig, axs = plt.subplots(1, 3, figsize=(6.5, 1.8), gridspec_kw={"width_ratios": [4, 1.3, 1.3]})
draw_matrix(axs[0], F, "bit flip on S (affine form)", hl=lambda i, j, v: (i, j) in ((0, 0), (0, 3)))
draw_matrix(axs[1], np.array([[0], [1], [1], [1]]), "row 1")
draw_matrix(axs[2], np.array([[1], [1], [1], [1]]), "image = (1,1,1)", hl=lambda i, j, v: i == 0)
save(fig, "m_flip")

# ---------- plots ----------
# Fig 1: Boolean cube graded by deficit N
from mpl_toolkits.mplot3d import Axes3D  # noqa
fig = plt.figure(figsize=(5.2, 4.2)); ax = fig.add_subplot(projection="3d")
pts = list(itertools.product([0, 1], repeat=3))
for a, b in itertools.combinations(pts, 2):
    if sum(x != y for x, y in zip(a, b)) == 1:
        ax.plot(*zip(a, b), color="#cccccc", lw=1)
tri = [(0, 1, 1), (1, 0, 1), (1, 1, 0)]
ax.add_collection3d(__import__("mpl_toolkits.mplot3d.art3d", fromlist=["x"]).Poly3DCollection(
    [tri], facecolor=BLUE, alpha=0.18, edgecolor=BLUE))
colN = {0: AQUA, 1: BLUE, 2: ORANGE, 3: GRAY}
for p in pts:
    N = 3 - sum(p)
    ax.scatter(*p, s=110 if p != (1, 1, 1) else 220, color=colN[N], edgecolor="white", lw=1.5,
               marker="*" if p == (1, 1, 1) else "o", depthshade=False)
    lab = {(1, 1, 1): "two-state (1,1,1)\nN=0", (0, 1, 1): "row 1", (1, 0, 1): "row 2",
           (1, 1, 0): "row 3", (0, 0, 0): "nothing\nN=3"}.get(p)
    if lab: ax.text(p[0] + 0.06, p[1] + 0.06, p[2] + 0.08, lab, fontsize=7.5, color=INK)
ax.set_xlabel("v_S"); ax.set_ylabel("v_D"); ax.set_zlabel("v_H")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_zticks([0, 1]); ax.view_init(22, 35)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=colN[n], label=f"N={n} ({d})")
                   for n, d in [(0, "1 state"), (1, "3 states: trilemma"), (2, "3 states"), (3, "1 state")]],
          loc="upper left", fontsize=7, frameon=False)
ax.set_title("Boolean cube graded by deficit N = 1+3+3+1")
save(fig, "f_cube")

# Fig 2: moment map / encodings
def bary(d):  # simplex -> 2D
    A = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]]); return d @ A
e1 = np.array([1, 0, 0.0]); K = 3000
R = special_ortho_group.rvs(3, size=K, random_state=2); U = unitary_group.rvs(3, size=K, random_state=3)
lin = np.array([r @ e1 for r in R]); sq = lin ** 2; su = np.array([np.abs(u @ e1.astype(complex)) ** 2 for u in U])
fig, axs = plt.subplots(1, 3, figsize=(9, 3.1))
A = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
for ax, title in zip(axs, ["SO(3), linear", "μ on S² ⊂ ℝ³ (SO(3)·e₁)", "μ on S⁵ ⊂ ℂ³ (SU(3)·e₁)"]):
    ax.add_patch(Polygon(A, closed=True, fill=False, ec=INK, lw=1.2)); ax.set_aspect("equal")
    ax.set_title(title, fontsize=9, pad=16); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    for (x, y), t in zip(A, ["S deficit\n(row 1)", "D deficit\n(row 2)", "H deficit\n(row 3)"]):
        ax.text(x, y + (0.06 if y > 0 else -0.13), t, ha="center", fontsize=7, color=INK2)
inside = np.all(lin >= 0, 1) & np.isclose(lin.sum(1), 1)
# linear: the l1 sum of the rotated deficit is not conserved
axs[0].cla(); ax0=axs[0]; ax0.set_aspect("auto"); [sp.set_visible(True) for k,sp in ax0.spines.items() if k in ("left","bottom")]; ax0.grid(True, axis="y")
ax0.hist(lin.sum(1), bins=40, color=ORANGE, ec="white", lw=0.4)
ax0.axvline(1, color=INK, lw=1.2); ax0.text(1.05, ax0.get_ylim()[1]*0.9, "required\nsum = 1", fontsize=7.5)
ax0.set_title("Linear: Σᵢ(Oδ)ᵢ not conserved", fontsize=9)
ax0.set_xlabel("S+D+H deficit after a random rotation"); ax0.set_ylabel("count")
ax0.text(0.02, -0.30, "SO(3)·e₁ meets Δ² only at e₁, e₂, e₃", transform=ax0.transAxes, fontsize=8, color=INK)
axs[1].scatter(*bary(sq).T, s=2, color=BLUE, alpha=0.35)
axs[2].scatter(*bary(su).T, s=2, color=AQUA, alpha=0.35)
for ax in axs[1:]:
    ax.set_xlim(-0.15, 1.15); ax.set_ylim(-0.2, 1.0)
    ax.text(0.5, -0.19, "μ is onto Δ²", ha="center", fontsize=8, color=INK)
save(fig, "f_encodings")

# Fig 3: Bargmann phase, real vs complex
def barg(a, b, c): return np.angle(np.vdot(a, b) * np.vdot(b, c) * np.vdot(c, a))
r = [special_ortho_group.rvs(3, random_state=10 + i) @ e1 for i in range(3 * 2000)]
c = [unitary_group.rvs(3, random_state=10 + i) @ e1.astype(complex) for i in range(3 * 2000)]
br = np.array([barg(*r[3*i:3*i+3]) for i in range(2000)]); bc = np.array([barg(*c[3*i:3*i+3]) for i in range(2000)])
fig, axs = plt.subplots(1, 2, figsize=(8, 2.6), sharey=True)
bins = np.linspace(-np.pi, np.pi, 41)
axs[0].hist(np.where(np.isclose(np.abs(br), np.pi), np.pi - 1e-6, br), bins=bins, color=BLUE, ec="white", lw=0.5)
axs[0].set_title("SO(3) states: phase is only 0 or π")
axs[1].hist(bc, bins=bins, color=AQUA, ec="white", lw=0.5); axs[1].set_title("SU(3) states: continuous phase")
for ax in axs:
    ax.set_xlabel("three-point geometric phase arg⟨ψ|ψ′⟩⟨ψ′|ψ″⟩⟨ψ″|ψ⟩ (rad)"); ax.set_xticks([-np.pi, 0, np.pi]); ax.set_xticklabels(["−π", "0", "π"])
axs[0].set_ylabel("count of 2000 triples")
save(fig, "f_phase")

# Fig 4: partial-satisfaction extensions, slice H = 1 and the guaranteed level
fig, axs = plt.subplots(1, 2, figsize=(8, 3.1))
ax = axs[0]; ax.set_aspect("equal")
ax.add_patch(Polygon([[0, 0], [1, 0], [0, 1]], closed=True, fc=BLUE, alpha=0.25, ec=BLUE, label=r"$\mathcal{C}$: z_S + z_D ≤ 1"))
ax.plot([0, 1], [0, 0], color=ORANGE, lw=3, label=r"$\mathcal{U}$: z_S = 0 or z_D = 0")
ax.plot([0, 0], [0, 1], color=ORANGE, lw=3)
ax.scatter([0.5], [0.5], s=40, color=INK, zorder=5); ax.text(0.53, 0.53, r"(½,½) ∈ $\mathcal{C}\setminus\mathcal{U}$", fontsize=7.5)
ax.scatter([1], [1], s=120, marker="*", color=AQUA, zorder=5); ax.text(0.78, 0.92, "(1,1) two-state", fontsize=7.5)
ax.set_xlim(-0.05, 1.1); ax.set_ylim(-0.05, 1.1); ax.set_xlabel("z_S"); ax.set_ylabel("z_D")
ax.set_title("Slice z_H = 1"); ax.legend(fontsize=7, loc="upper right", frameon=False, bbox_to_anchor=(1.0, 0.82))
ax = axs[1]
cats = [r"$\mathcal{C}$ (budget)", r"$\mathcal{U}$ (sacrifice)", r"$\mathcal{M}$ (z_H ∈ {0,1})"]; vals = [2/3, 0, 1/2]
b = ax.bar(cats, vals, color=[BLUE, ORANGE, AQUA], width=0.55)
for rect, v, t in zip(b, vals, ["2/3", "0", "1/2"]):
    ax.text(rect.get_x() + rect.get_width() / 2, v + 0.02, t, ha="center", fontsize=9, color=INK)
ax.set_ylim(0, 1); ax.set_ylabel("val = sup min_i z_i"); ax.set_title("max-min value of each reading")
ax.grid(axis="x", visible=False)
save(fig, "f_extensions")

# Fig 5: continuous one-state flows, B1 (rates vanish on face) vs B2 (projection)
def b1(y0, k=1.0, T=12, n=2000):
    y = np.array(y0, float); out = [y.copy()]; dt = T / n
    for _ in range(n):
        Y = y.sum(); y = y + dt * (-k * y * (Y - 1)); out.append(y.copy())
    return np.array(out)
def b2(y0, k=1.0, T=12, n=4000):
    y = np.array(y0, float); out = [y.copy()]; dt = T / n
    for _ in range(n):
        if y.sum() > 1 + 1e-9:
            y = y + dt * (-k * y); y = np.maximum(y, 0)
            if y.sum() < 1: y = y + (1 - y.sum()) / 3
        else:
            y = y + dt * (-k * (y - y.sum() / 3))
        out.append(y.copy())
    return np.array(out)
starts = [[1, 0.9, 0.2], [0.9, 0.3, 0.8], [0.2, 0.7, 1.0], [1, 1, 1], [0.6, 1.0, 0.5], [1.0, 0.4, 0.4]]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.5))
for ax, f, t in zip(axs, [b1, b2], ["Model I (rate vanishes on the face)", "Model II (projection)"]):
    ax.add_patch(Polygon(A, closed=True, fill=False, ec=INK, lw=1)); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    for s0 in starts:
        tr = f(s0); d = tr / tr.sum(1, keepdims=True)   # deficit shares on the simplex
        p = bary(d); ax.plot(*p.T, color=BLUE, lw=1.4); ax.scatter(*p[0], s=14, color=GRAY); ax.scatter(*p[-1], s=26, color=ORANGE, zorder=4)
    ax.scatter(*bary(np.ones(3) / 3), marker="+", s=80, color=INK)
    ax.set_title(t, fontsize=9)
    for (x, y), tt in zip(A, ["S deficit", "D deficit", "H deficit"]):
        ax.text(x, y + (0.05 if y > 0 else -0.09), tt, ha="center", fontsize=7, color=INK2)
    ax.set_xlim(-0.1, 1.1); ax.set_ylim(-0.15, 0.95)
axs[0].text(0.5, -0.14, "shares conserved: start (gray) = limit (orange)", ha="center", fontsize=7.5)
axs[1].text(0.5, -0.14, "shares → barycentre (+) as t → ∞", ha="center", fontsize=7.5)
save(fig, "f_flows")

# Fig 6: ordering advantage heatmap  Δ = y e^{-ks}(e^{kgs} − e^{kgs e^{-pt}})
k = p = g = y = 1.0
s = np.linspace(0, 4, 200); t = np.linspace(0, 4, 200); S, T = np.meshgrid(s, t)
Dl = y * np.exp(-k * S) * (np.exp(k * g * S) - np.exp(k * g * S * np.exp(-p * T)))
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.1))
im = axs[0].imshow(Dl, origin="lower", extent=[0, 4, 0, 4], cmap="Blues", aspect="auto")
axs[0].set_xlabel("resolution time t_res"); axs[0].set_ylabel("precondition time t_pre"); axs[0].grid(False)
axs[0].set_title("adv_i(t_pre, t_res), κ = β = θ₀ = y_i(0) = 1")
fig.colorbar(im, ax=axs[0], label="adv_i")
for gg, col in [(1.0, BLUE), (0.5, ORANGE), (0.0, AQUA)]:
    tt = np.linspace(0, 4, 200)
    axs[1].plot(tt, np.exp(-2) * (np.exp(2 * gg) - np.exp(2 * gg * np.exp(-tt))), color=col, lw=2, label=f"θ₀ = {gg:g}")
axs[1].set_xlabel("precondition time t_pre (t_res = 2)"); axs[1].set_ylabel("adv_i"); axs[1].legend(frameon=False, fontsize=8)
axs[1].set_title("adv_i = 0 when θ₀ = 0")
save(fig, "f_order")

# Fig 7: monoid sizes per regime (from brute force)
fig, ax = plt.subplots(figsize=(7.5, 2.6))
reg = ["one-state\nignored", "one-state\nenforced", "two-state\nignored", "two-state\nenforced"]
tot = [1106, 17063, 172, 725]; idem = [202, 1480, 54, 91]
x = np.arange(4); w = 0.38
b1_ = ax.bar(x - w / 2 - 0.01, tot, w, color=BLUE, label="monoid size")
b2_ = ax.bar(x + w / 2 + 0.01, idem, w, color=ORANGE, label="idempotents")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(reg); ax.legend(frameon=False, fontsize=8)
for bb in list(b1_) + list(b2_):
    ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() * 1.12, f"{int(bb.get_height())}", ha="center", fontsize=7.5, color=INK)
ax.set_ylim(10, 60000); ax.set_title("Monoids M_r (total maps); units ≅ S₃ in all four"); ax.grid(axis="x", visible=False)
save(fig, "f_monoid")
print("figures written to", OUT)
