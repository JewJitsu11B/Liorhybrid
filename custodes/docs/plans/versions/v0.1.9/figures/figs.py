"""Figures for V0.1.9_PLAN rev. 2, from one data source.

- dag.dot: the step dependency graph with state, built from STEPS.
- check: the "Depends on" column of the plan's step table must equal STEPS' edges (refuses on mismatch).
- mut.tex: pgfplots chart of mutation kill rates before/after s0e (numbers from s0e_report.md).
- gaps.tex: pgfplots chart of the audit gap count by stage (numbers from s0a/s0c/s0int reports).
Usage: python figs.py PLAN.md OUTDIR (or build.sh beside this file)
"""
import re
import sys
from pathlib import Path

# id: (label, wave, deps, state). States: done, built (on a branch, not on main), open, held.
STEPS = {
    "P": ("v0.1.8.2 tag\n+ v0.1.8.3 key batch", -1, [], "held"),
    "0": ("0 close audit gaps", 0, ["P"], "built"),
    "1": ("1 S-B1\nlocal-to-global", 1, ["0"], "open"),
    "2": ("2 S-B2 semantic\nholonomy", 1, ["0"], "open"),
    "3": ("3 S-B3 signaling", 1, ["0"], "open"),
    "4": ("4 S-B4/5 exposure,\npersuasion", 1, ["0"], "open"),
    "4b": ("4b held-out\nmachinery", 1, ["0"], "open"),
    "4c": ("4c ESS,\npotential games", 1, ["0"], "open"),
    "5": ("5 imaging reqs,\nvenv, generator", 1, ["0"], "open"),
    "6": ("6 Lean\nstacked bound", 1, ["0"], "open"),
    "7": ("7 decoders, pixel checkers", 2, ["5"], "open"),
    "8": ("8 Lean kernel side", 2, ["5", "6"], "open"),
    "9": ("9 design rules, verdict", 2, ["6", "7"], "open"),
    "10": ("10 budget LP", 2, ["6"], "open"),
    "11": ("11 decision layer, holonomy", 3, ["7", "8", "9", "2"], "open"),
    "12": ("12 imaging corpus", 3, ["7", "8", "9", "10"], "open"),
    "13": ("13 wiring", 4, [str(i) for i in range(1, 13)] + ["4b", "4c"], "open"),
    "14": ("14 release v0.1.9", 5, ["13", "P"], "open"),
}
CRITICAL = ["P", "0", "5", "7", "9", "11", "12", "13", "14"]
CRIT_EDGES = {("P","0"),("0","5"),("5","7"),("7","9"),("9","11"),("9","12"),("11","13"),("12","13"),("13","14")}

# Step 0 parts (for the subgraph): state from the agent reports of 19 Dec 2026.
STEP0 = {
    "0a": ("0a audit the auditor (s0a)", "built"),
    "0b": ("0b faults, Z3, Rust, GUI (s0b-s0d)", "built"),
    "0c": ("0c adequacy: mutation, conditions (s0a, s0e)", "built"),
    "0d": ("0d image is not dynamics", "open"),
}

STYLE = {  # grayscale + text so state never depends on color alone
    "done": 'style="filled", fillcolor="#d9d9d9"',
    "built": 'style="filled,dashed", fillcolor="#efefef"',
    "open": 'style="solid"',
    "held": 'style="filled,bold", fillcolor="#ffffff", peripheries=2',
}


def dot() -> str:
    out = ['digraph v019 {', 'rankdir=TB; nodesep=0.08; ranksep=0.32; newrank=true;',
           'node [shape=box, fontname="Helvetica", fontsize=11, margin="0.04,0.03", width=0.3, height=0.3];',
           'edge [color="#666666", arrowsize=0.6];']
    for sid, (label, wave, _deps, state) in STEPS.items():
        tag = {"done": "done", "built": "built, not on main", "open": "open", "held": "held"}[state]
        pen = ', penwidth=2.2' if sid in CRITICAL else ''
        out.append(f'"{sid}" [label="{label}\\n[{tag}]", {STYLE[state]}{pen}];')
    for sid, (_l, _w, deps, _s) in STEPS.items():
        for d in deps:
            if sid == "13" and d not in ("12", "11", "4c", "4b", "1", "2", "3", "4"):
                continue  # 13 depends on all; draw only the last of each chain to keep it readable
            crit = (d, sid) in CRIT_EDGES
            out.append(f'"{d}" -> "{sid}"' + (' [penwidth=2.2, color="#191919"]' if crit else '') + ';')
    out.append('}')
    return "\n".join(out)


def check(plan: str) -> list:
    """The plan table's Depends-on column (ids only, "1 to 12" expanded) must equal STEPS. Returns mismatches."""
    errs = [f"critical edge {e} is not a dependency" for e in CRIT_EDGES if e[0] not in STEPS[e[1]][2]]
    rows = re.findall(r"^\| (P|\d+[bc]?) \| -?\d \| [^|]+ \| .*? \| ([^|]*?) \|$", plan, re.M)
    if not rows:
        return ["no step rows parsed from the plan table"]
    seen = set()
    for sid, deps_txt in rows:
        seen.add(sid)
        if sid not in STEPS:
            errs.append(f"table step {sid} not in figure data")
            continue
        t = deps_txt.replace("1 to 12", " ".join(str(i) for i in range(1, 13)))
        got = set(re.findall(r"(?<![\w.])(P|\d+[bc]?)(?![\w.])", t)) - {"none"}
        if got != set(STEPS[sid][2]):
            errs.append(f"step {sid}: table {sorted(got)} vs figure {sorted(STEPS[sid][2])}")
    missing = set(STEPS) - seen
    if missing:
        errs.append(f"steps in figure but not in table: {sorted(missing)}")
    return errs


MUT = [  # module, before, after (s0e_report.md, final run 19 Dec 2026)
    ("specs", 0.721, 0.986), ("coop", 0.0, 0.985), ("marginal", 0.059, 0.978), ("sat", 0.271, 0.993),
    ("voting", 0.0, 1.0), ("moderation", 0.0, 1.0), ("iis", 0.0, 1.0),
]


def mut_tex() -> str:
    names = ",".join(m for m, _b, _a in MUT)
    before = " ".join(f"({b},{m})" for m, b, _a in MUT)
    after = " ".join(f"({a},{m})" for m, _b, a in MUT)
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[xbar=1pt, area legend, width=0.86\linewidth, height=6.2cm, xmin=0, xmax=1.08, bar width=5pt,
  symbolic y coords={{{names}}}, ytick=data, y dir=reverse, enlarge y limits=0.1,
  xlabel={{kill rate (killed / mutants; equivalents not counted)}}, xtick={{0,0.25,0.5,0.75,1}},
  axis x line*=bottom, axis y line*=left, tick label style={{font=\footnotesize}}, label style={{font=\footnotesize}},
  xmajorgrids, grid style={{draw=black!12}}, extra x ticks={{0.967}}, extra x tick labels={{floor 0.967}},
  extra x tick style={{grid=major, major grid style={{dashed, black!75, thick}}, ticklabel pos=upper, tick label style={{font=\scriptsize}}}}, legend style={{font=\footnotesize, draw=none, at={{(0.5,1.10)}}, anchor=south}}, legend columns=3]
\addplot[fill=s1, draw=none, nodes near coords={{\pgfmathprintnumber[fixed,precision=3]{{\pgfplotspointmeta}}}}, nodes near coords style={{font=\scriptsize, text=black!80}}, point meta=x] coordinates {{{before}}};
\addplot[fill=s2, draw=none] coordinates {{{after}}};
\legend{{before (existing tests), after s0e}}
\end{{axis}}
\end{{tikzpicture}}"""


GAPS = [  # stage, gaps, note
    ("wave 3 tree (18 Dec)", 18, "measured"), ("s0c branch", 1, "measured"),
    ("int, new mutation rule", 29, "measured"), ("int + s0e", 0, "expected"),
]


def gaps_tex() -> str:
    names = ",".join("{" + s + "}" for s, _g, _n in GAPS)
    meas = " ".join("({" + s + "}," + str(g) + ")" for s, g, n in GAPS if n == "measured")
    exp = " ".join("({" + s + "}," + str(g) + ")" for s, g, n in GAPS if n == "expected")
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[ybar, width=0.8\linewidth, height=4.8cm, ymin=0, ymax=34, bar width=16pt,
  symbolic x coords={{{names}}}, xtick={{{names}}}, x tick label style={{font=\footnotesize, align=center, text width=2.6cm}},
  ylabel={{audit gaps}}, label style={{font=\footnotesize}}, tick label style={{font=\footnotesize}},
  axis x line*=bottom, axis y line*=left, ymajorgrids, grid style={{draw=black!12}},
  nodes near coords, nodes near coords style={{font=\footnotesize}}, enlarge x limits=0.18]
\addplot[fill=s1, draw=none, bar shift=0pt] coordinates {{{meas}}};
\addplot[draw=s1, pattern=north east lines, pattern color=s1, bar shift=0pt, nodes near coords={{0, expected}}] coordinates {{{exp}}};
\end{{axis}}
\end{{tikzpicture}}"""


def main() -> int:
    plan = Path(sys.argv[1]).read_text(encoding="utf-8")
    out = Path(sys.argv[2])
    (out / "dag.dot").write_text(dot(), encoding="utf-8")
    (out / "mut.tex").write_text(mut_tex(), encoding="utf-8")
    (out / "gaps.tex").write_text(gaps_tex(), encoding="utf-8")
    errs = check(plan)
    for e in errs:
        print("MISMATCH:", e)
    print(f"steps {len(STEPS)}, step-0 parts {len(STEP0)}, mismatches {len(errs)}")
    return 2 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
