"""Reading-path consistency check for FM rev. 20: every \\pathfn{L}{...}{next} sits at a stop of path L, and its
'next' is the following stop in \\pathstops{L}, or empty at the path's end; every stop of every path carries a
\\pathfn for that path; every stop label exists. Exit 2 on any mismatch. Usage: python3 pathcheck.py SRC_DIR"""
import re
import sys
from pathlib import Path

src = Path(sys.argv[1])


def expand(name: str) -> str:
    t = (src / name).read_text(encoding="utf-8")
    return re.sub(r"\\input\{(sec_[a-z0-9_]+)(\.tex)?\}", lambda m: expand(m.group(1) + ".tex"), t)


doc = expand("fm_rev20.tex")
paths = {k: v.split(",") for k, v in re.findall(r"\\pathstops\{(\w)\}\{([^}]*)\}", doc)}
allstops = {s for v in paths.values() for s in v}
labels = set(re.findall(r"\\label\{([^}]+)\}", doc))
bad = [f"stop label missing: {s}" for s in sorted(allstops - labels)]
body = doc.split(r"\begin{document}", 1)[1]
tok = re.compile(r"\\label\{([^}]+)\}|\\pathfn\{(\w)\}\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\{([^}]*)\}")
cur, seen = None, set()
for m in tok.finditer(body):
    if m.group(1):
        if m.group(1) in allstops:
            cur = m.group(1)
        continue
    L, nxt = m.group(2), m.group(3)
    stops = paths[L]
    if cur not in stops:
        bad.append(f"path {L}: recap at {cur}, which is not one of its stops")
        continue
    i = stops.index(cur)
    want = stops[i + 1] if i + 1 < len(stops) else ""
    if nxt != want:
        bad.append(f"path {L} at {cur}: next {nxt or '(end)'}, list says {want or '(end)'}")
    seen.add((L, cur))
for L, stops in paths.items():
    for s in stops:
        if (L, s) not in seen:
            bad.append(f"path {L}: stop {s} has no recap for the path")
print(f"paths {len(paths)}, stops {sum(map(len, paths.values()))}, recaps checked {len(seen)}, mismatches {len(bad)}")
for b in bad:
    print("  " + b)
sys.exit(2 if bad else 0)
