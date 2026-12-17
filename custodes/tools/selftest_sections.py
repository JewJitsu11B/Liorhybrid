#!/usr/bin/env python3
"""Turn custodiet-selftest-advanced-results.json into LaTeX: a section for the paper and one for the A/B report.

    python tools/selftest_sections.py RESULTS.json PAPER_SECTION.tex REPORT_SECTION.tex

Every number in the output is read from the results file; nothing is typed by hand.
"""
import json
import sys
from collections import Counter
from typing import Any

# The results file is JSON written by selftest_advanced.py: json gives Any for its values.
Results = dict[str, Any]
Row = dict[str, Any]   # one claim or one mutant of the results

LAYER = {"script": "Lean data read by a re-check", "code": "a re-check's own code",
         "kernel": "a Lean module (the kernel must refuse)", "paper": "the paper itself",
         "gate": "a gate program (G0 must notice)"}


ESC = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$", "{": r"\{",
       "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}", "-": "-{}", "\u2014": ", ", "\u2013": "-{}"}


def tex(s: str) -> str:
    return "".join(ESC.get(ch, ch) for ch in str(s))


def why(c: Row) -> str:
    """A readable reason: for a gate claim, the gates that failed and the first reason only."""
    w: str = c["why"]
    if c["kind"] == "gate" and "First reasons:" in w:
        gates, reasons = w.split("First reasons:", 1)
        uniq = sorted({g.strip() for g in gates.replace("ERROR G3: export of;", "").split(";") if g.strip()})
        first = reasons.split("|")[0].strip()
        w = f"{', '.join(uniq)}. First reason: {first[:200]}"
    return w


def tables(r: Results) -> tuple[str, str]:
    claims: list[Row] = r["claims"]
    muts: list[Row] = r["mutants"]
    ck = Counter(c["kind"] for c in claims)
    held = Counter(c["kind"] for c in claims if c["ok"] is True)
    nc = Counter(c["kind"] for c in claims if c["ok"] is None)
    a = [r"\begin{tabular}{@{}lrrr@{}}\toprule", r"claim kind & stated & held & not checkable\\\midrule"]
    for k in ("count", "total", "version", "gate"):
        if ck[k]:
            a.append(f"{k} & {ck[k]} & {held[k]} & {nc[k]}\\\\")
    a.append(r"\bottomrule\end{tabular}")
    lk = Counter(m["layer"] for m in muts)
    cl = Counter(m["layer"] for m in muts if m["caught"])
    b = [r"\begin{tabular}{@{}lrr@{}}\toprule", r"planted fault in & planted & caught for the stated reason\\\midrule"]
    for k in ("script", "code", "kernel", "paper", "gate"):
        if lk[k]:
            b.append(f"{tex(LAYER[k])} & {lk[k]} & {cl[k]}\\\\")
    b.append(r"\bottomrule\end{tabular}")
    return "\n".join(a), "\n".join(b)


def problems(r: Results) -> list[str]:
    out = [f"{tex(c['id'])}: {tex(why(c))}" for c in r["claims"] if c["ok"] is False]
    out += [f"{tex(m['id'])} ({tex(m['layer'])}): {tex(m['why'])}" for m in r["mutants"] if not m["caught"]]
    out += [tex(p) for p in r["problems"]]
    return out


def findings(r: Results) -> list[str]:
    out = [f"{tex(c['id'])}: {tex(c['why'])}" for c in r["claims"] if c["ok"] is None]
    out += [f"{tex(m['id'])}: {tex(m['note'])}" for m in r["mutants"] if m.get("note")]
    return out


def items(xs: list[str]) -> str:
    return ("\\begin{itemize}\n" + "\n".join(f"\\item {x}" for x in xs) + "\n\\end{itemize}") if xs else "None."


def paper_section(r: Results) -> str:
    ta, tb = tables(r)
    nm, ncau = len(r["mutants"]), sum(m["caught"] for m in r["mutants"])
    nclaim = len(r["claims"])
    nfail = sum(c["ok"] is False for c in r["claims"])
    nheld = sum(c["ok"] is True for c in r["claims"])
    return rf"""\sect{{Self-test of this report}}\phantomsection\label{{sec:selftest}}
Every checkable claim in this report was tested against the repository by the command \code{{custodiet selftest -{{}}-advanced}}, in two directions. \textbf{{A:}} each count, total, version and gate claim was recomputed and compared with the number printed here (read from this file's source, never copied by hand). \textbf{{B:}} faults were planted, one at a time and in a copy of the repository, in every layer that backs a claim; each had to be caught, and caught for its stated reason (a named failing check, a kernel refusal, a gate failure under G0). A crash does not count as a catch. The repository was hashed before and after and was unchanged.

\textbf{{Result: {tex(r['verdict'])}.}} {nheld} of {nclaim} claims held and {nclaim - nheld - nfail} could not be checked (see the notes); {nfail} did not hold. {ncau} of {nm} planted faults were caught for their stated reason.

\begin{{center}}\small
{ta}
\qquad
{tb}
\end{{center}}

\textbf{{Problems found}} (each is a defect in the stack or this text, recorded here rather than hidden):
{items(problems(r))}

\textbf{{Further notes}} (no verdict):
{items(findings(r))}

Not tested, by design: statement fidelity (the ledger's trusted row), the cited background results, and the timing and memory figures, which describe another machine. Rerun with \code{{bash tools/setup\_env.sh}} then \code{{custodiet selftest -{{}}-advanced}}; the plan is \code{{docs/plans/SELFTEST\_ADVANCED\_PLAN.md}}.
"""


NO = r"\textbf{NO}"


def report_section(r: Results) -> str:
    ta, tb = tables(r)
    rows = "\n".join(f"{tex(m['layer'])} & {tex(m['id'])} & {'yes' if m['caught'] else NO}\\\\"
                     for m in r["mutants"])
    return rf"""\section*{{Advanced A/B test: the paper ``Keeping global obstructions out of local proofs''}}
\textbf{{Bottom line: {tex(r['verdict'])}.}} {tex(r['bottom_line'])}

The basic test above checks certificates one at a time. The advanced test checks the paper: every count, total, version and gate claim is recomputed (A), and planted faults in every layer behind those claims must be caught for the right reason (B). It ran in {r['secs']:.0f} s with {r['jobs']} parallel jobs.

\begin{{center}}\small
{ta}
\qquad
{tb}
\end{{center}}

\textbf{{What did not hold, and why:}}
{items(problems(r))}

\textbf{{Notes for the author:}}
{items(findings(r))}

\begin{{small}}\begin{{longtable}}{{@{{}}llc@{{}}}}\toprule
layer & planted fault & caught\\\midrule\endhead
{rows}
\bottomrule\end{{longtable}}\end{{small}}
"""


if __name__ == "__main__":
    res: Results = json.load(open(sys.argv[1]))
    open(sys.argv[2], "w").write(paper_section(res))
    open(sys.argv[3], "w").write(report_section(res))
    print("wrote", sys.argv[2], sys.argv[3])
