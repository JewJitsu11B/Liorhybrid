"""Figures for the toy models and the exhibit-coding matrix (static PDF; validated default palette slots 1-3)."""
from __future__ import annotations
from fractions import Fraction
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})

def clean(ax: Axes) -> None:
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

# Fig: feedback loop p_t = p0 rho^t / (p0 rho^t + 1 - p0)
fig, ax = plt.subplots(figsize=(5.2, 2.6))
p0 = Fraction(1, 20)
for rho, col, lab in [(Fraction(11, 10), S1, "ρ = 1.1"), (Fraction(13, 10), S2, "ρ = 1.3"), (Fraction(16, 10), S3, "ρ = 1.6")]:
    ts = list(range(0, 31)); ys = [float(p0 * rho**t / (p0 * rho**t + 1 - p0)) for t in ts]
    ax.plot(ts, ys, color=col, lw=2); ax.text(30.4, ys[-1], lab, color=INK, va="center", fontsize=8)
clean(ax); ax.set_xlim(0, 34); ax.set_ylim(0, 1.02)
ax.set_xlabel("ranking round t"); ax.set_ylabel("feed share $p_t$ of type A")
fig.tight_layout(); fig.savefig("figs/model_feedback.pdf"); plt.close(fig)

# Fig: lemons model c*(m) = max(0, 1 - m/a), a = g0 V / R = 1
fig, ax = plt.subplots(figsize=(5.2, 2.4))
ms = [i / 100 for i in range(0, 151)]
ax.plot(ms, [max(0.0, 1 - m) for m in ms], color=S1, lw=2)
ax.axvspan(1, 1.5, color="#efefef", lw=0)
ax.text(1.03, 0.85, "collapse region\n$m\\geq a$: only $c^*=0$", fontsize=8, color=INK)
ax.annotate("threshold $m=a=g_0V/R$", xy=(1, 0), xytext=(0.55, 0.75), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
clean(ax); ax.set_xlim(0, 1.5); ax.set_ylim(0, 1.02)
ax.set_xlabel("planted / misdated / coerced clip volume m  (units of a)")
ax.set_ylabel("limiting credibility $c^*$")
fig.tight_layout(); fig.savefig("figs/model_lemons.pdf"); plt.close(fig)

# Fig: exhibit x theme coding matrix (author's purposive coding; n = 15; not a sample statistic)
# Codes come from the checked coding file: 0 absent, 1 present, 2 contested (hatched).
import json
from matplotlib.patches import Rectangle
_m = json.load(open("coding_matrix.json"))
themes = [f"{t['id']}" for t in _m["themes"]]
rows = [(r["label"], r["codes"]) for r in _m["rows"]]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
data = [r[1] for r in rows]
ax.imshow([[1 if v == 1 else 0 for v in r] for r in data], cmap=ListedColormap(["#f4f4f4", "#257de0"]),
          aspect="auto", vmin=0, vmax=1)
for i in range(len(rows)):
    for j in range(len(themes)):
        if data[i][j] == 1: ax.text(j, i, "●", ha="center", va="center", color="white", fontsize=7)
        elif data[i][j] == 2:
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#f4f4f4", edgecolor="#257de0", hatch="////", lw=0))
            ax.text(j, i, "?", ha="center", va="center", color="#0b3a73", fontsize=8, fontweight="bold")
ax.set_xticks(range(len(themes))); ax.set_xticklabels(themes, fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
ax.xaxis.tick_top()
for y in (7.5, 11.5): ax.axhline(y, color=INK, lw=1)
ax.set_xticks([x + 0.5 for x in range(len(themes) - 1)], minor=True)
ax.set_yticks([y + 0.5 for y in range(len(rows) - 1)], minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
for s_ in ax.spines.values(): s_.set_visible(False)
for y, lab in [(3.5, "Gaza"), (9.5, "Israel"), (13, "West")]:
    ax.text(5.75, y, lab, rotation=270, va="center", ha="left", fontsize=8, color=INK)
fig.tight_layout(); fig.savefig("figs/coding_matrix.pdf"); plt.close(fig)
print("ok")
