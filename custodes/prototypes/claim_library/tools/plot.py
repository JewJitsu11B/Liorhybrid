"""Draw the network of view.html as a figure: python tools/plot.py network.pdf (needs matplotlib). Same layout rule and colors as the page."""
import collections, json, math, os, pathlib, sys, tomllib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
ROOT = pathlib.Path(os.environ.get('REGISTRY_ROOT') or pathlib.Path(__file__).resolve().parent.parent); t = (ROOT / 'view.html').read_text(encoding='utf-8')
X = json.JSONDecoder().raw_decode(t[t.index('const X=') + 8:])[0]; N = X['nodes']
COL = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#7A5195', '#8A6D00', '#3B6E8F']; col = {p[0]: COL[i % 7] for i, p in enumerate(X['papers'])}; col['axiom'] = '#1d2430'
by = collections.defaultdict(list); nb = collections.defaultdict(list)
for i, n in N.items():
    if n['d'] is not None: by[n['d']].append(i)
for a, c, k, p in X['der']:
    for x in p if a else []: nb[a].append(x); nb[x].append(a)
for k, s in X['kill'].items(): nb[k] += s; [nb[x].append(k) for x in s]
x0 = 0; L = []
for d in sorted(by): s = math.ceil(len(by[d]) / 46); L.append((by[d], s, x0)); x0 += s * 46 + 150
pos = {}
for _ in range(14):
    for l, s, lx in L:
        key = {i: (np.mean([pos.get(j, (0, 0))[1] for j in nb[i] if N[j]['d'] is not None] or [pos.get(i, (0, 0))[1]]), i) for i in l}
        rows = math.ceil(len(l) / s); step = max(20, 900 / max(rows, 14))
        for k, i in enumerate(sorted(l, key=key.get)): pos[i] = (lx + (k % s) * 46, (k // s - (rows - 1) / 2) * step)
fig, ax = plt.subplots(figsize=(6.5, 4.1)); u = np.linspace(0, 1, 24)[:, None]
for full in (0, 1):
    seg = []
    for a, c, k, p in X['der']:
        if not a or bool(c) != bool(full) or a not in pos: continue
        for x in p:
            if x in pos: (xa, ya), (xb, yb) = pos[x], pos[a]; m = (xa + xb) / 2; P = np.array([[xa, ya], [m, ya], [m, yb], [xb, yb]]); seg.append((1 - u)**3 * P[0] + 3 * (1 - u)**2 * u * P[1] + 3 * (1 - u) * u**2 * P[2] + u**3 * P[3])
    ax.add_collection(LineCollection(seg, colors='#8b97a8', linewidths=.35, alpha=.45, linestyles='-' if full else (0, (5, 4)), zorder=1))
seg = []
for k, s in X['kill'].items():
    for x in s: (xa, ya), (xb, yb) = pos[x], pos[k]; m = (xa + xb) / 2; P = np.array([[xa, ya], [m, ya], [m, yb], [xb, yb]]); seg.append((1 - u)**3 * P[0] + 3 * (1 - u)**2 * u * P[1] + 3 * (1 - u) * u**2 * P[2] + u**3 * P[3])
ax.add_collection(LineCollection(seg, colors='#b0606a', linewidths=.45, alpha=.6, linestyles=(0, (2, 2)), zorder=2))
alive = [i for i in pos if N[i]['p'] != 'corpse']; dead = [i for i in pos if N[i]['p'] == 'corpse']
ax.scatter(*zip(*[pos[i] for i in alive]), s=9, c=[col[N[i]['p']] for i in alive], zorder=3, linewidths=0)
if dead: ax.scatter(*zip(*[pos[i] for i in dead]), s=9, marker='s', c='#7b8494', zorder=3, linewidths=0)
bad = [i for i in pos if N[i]['state'] == 'refuted']; ax.scatter(*zip(*[pos[i] for i in bad]), s=42, facecolors='none', edgecolors='#c22030', linewidths=1.1, zorder=4)
ax.invert_yaxis(); ax.axis('off'); used = [p for p in col if any(N[i]['p'] == p for i in pos)]; label = {'axiom': 'Lean axioms', **{p['id']: p['label'] for p in tomllib.loads((ROOT / 'papers.toml').read_text(encoding='utf-8'))['paper'] if 'label' in p}}
dot = lambda c, **k: Line2D([], [], marker='o', ls='', color=c, ms=4, **k)
fig.legend(handles=[dot(col[p], label=label.get(p, p)) for p in used] + [Line2D([], [], marker='s', ls='', color='#7b8494', ms=4, label='dead idea')] + [Line2D([], [], marker='o', ls='', mfc='none', mec='#c22030', ms=6, label='refuted')], loc='lower center', ncol=4, frameon=False, fontsize=7, handletextpad=.2, columnspacing=1.2)
fig.subplots_adjust(0, .11, 1, 1); fig.savefig(sys.argv[1], transparent=True); print(len(alive), len(bad), len(dead))
