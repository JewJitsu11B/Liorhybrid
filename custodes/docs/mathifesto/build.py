"""Build the Mathifesto: MATHIFESTO.md and the styled MATHIFESTO.pdf, from three sources.

  prose_verbatim.md  Sam's text exactly as he wrote it. Never edited. Every paragraph must come out unchanged
                     and in order in the Markdown, and (as words) in the PDF; the build fails otherwise.
  poster_text.toml   the approved toolchain rows (R1), reused for the battery table.
  ../../steps.toml   the registry; every step id the battery table names must exist there, so the table cannot
                     claim a check the runner does not run.

Usage (from the repo root):  ~/.venvs/custodes/bin/python docs/mathifesto/build.py
Needs lualatex (fontspec, tcolorbox, eso-pic, titlesec, fancyhdr, booktabs, tikz) and, for the PDF word check,
pdftotext. The display face is Franklin Gothic Heavy Italic when present (the posters' face), else TeX Gyre Heros.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REPO_URL = "https://github.com/JewJitsu11B/custodiet-scientiam"
DISPLAY_FONT = Path("/mnt/c/Windows/Fonts/FRAHVIT.TTF")

# The poster's 16 tools -> the registered steps that run them. Checked against steps.toml at build time.
TOOL_STEPS: dict[str, list[str]] = {
    "mypy": ["mypy"],
    "Pyright": ["pyright"],
    "Beartype": ["beartype"],
    "jaxtyping": ["pytest_scripts", "beartype"],
    "SymPy": ["pytest_scripts"],
    "Lean 4 + Mathlib + Physlib": ["g1", "g2", "g3", "g4", "g5", "g7"],
    "Hypothesis": ["pytest_scripts"],
    "pytest": ["pytest_scripts"],
    "Z3": ["z3"],
    "python-flint / Arb": ["arb_enclosures", "arb_mediation_exact"],
    "SageMath": ["sage_homology"],
    "Cadabra": ["cadabra_tensors"],
    "Pint": ["pytest_scripts"],
    "CrossHair": ["crosshair"],
    "Mutmut": ["mutmut"],
    "Rust Clippy": ["clippy"],
}

# Pull quotes: Sam's own lines only, shown again in the PDF margin boxes after the paragraph that holds them.
PULL = [
    "It is automated Pauli so that one may Dirac more freely.",
    "The purpose of reconnaissance is not to vindicate the map. It is to return with a better one.",
    "When failure is not an option, the ability to fail safely is a necessity.",
]


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def load() -> tuple[list[str], list[list[str]], dict[str, dict[str, object]]]:
    prose = paragraphs((HERE / "prose_verbatim.md").read_text(encoding="utf-8"))
    rows: list[list[str]] = tomllib.loads((HERE / "poster_text.toml").read_text(encoding="utf-8"))["R1_toolchain"]["rows"]
    steps = {s["id"]: s for s in tomllib.loads((ROOT / "steps.toml").read_text(encoding="utf-8"))["step"]}
    names = [r[0] for r in rows]
    if names != list(TOOL_STEPS):
        raise SystemExit(f"battery map and poster rows differ: {names} vs {list(TOOL_STEPS)}")
    missing = sorted({i for ids in TOOL_STEPS.values() for i in ids} - set(steps))
    if missing:
        raise SystemExit(f"battery table names steps the registry does not have: {missing}")
    return prose, rows, steps


def is_heading(p: str) -> bool:
    return p.endswith(":") and len(p) < 40 and "\n" not in p


# ---------------------------------------------------------------- Markdown

def markdown(prose: list[str], rows: list[list[str]], steps: dict[str, dict[str, object]]) -> str:
    out = [f"# {prose[0]}", "",
           "> **Mission file:** Custodiet Scientiam. **Crew:** eight billion. **Rescue vehicle:** none. "
           "**Classification:** unrepeatable.", "",
           "![I don't get to decide what nature says](nature_says.png)", "",
           "<!-- prose: verbatim from prose_verbatim.md; do not edit here -->", ""]
    for p in prose[1:]:
        out += [f"## {p}" if is_heading(p) else p, ""]
    out += ["<!-- /prose -->", "", "---", "", "![The Odyssey Mission](odyssey_mission_pipeline_2x.png)", "", "## Appendix A: the battery, as built", "",
            "Every tool on the poster, and the registered steps (`steps.toml`) that run it. "
            "The build refuses to name a step the runner does not have.", "",
            "| Tool | What it checks | Steps |", "|---|---|---|"]
    for name, what in rows:
        out.append(f"| {name} | {what} | {', '.join('`' + i + '`' for i in TOOL_STEPS[name])} |")
    out += ["", "The full registry, in display order:", "", "| Step | Group | What it does |", "|---|---|---|"]
    for sid, s in steps.items():
        out.append(f"| `{sid}` | {s.get('group', '')} | {s.get('title', '')} |")
    out += ["", "## Appendix B: run the salvo yourself", "",
            f"Source: <{REPO_URL}>", "",
            "```", "pip install custodiet-scientiam",
            "python -m custodes_cert.runner --ci --report-dir report", "```", "",
            "The runner writes `report/report.md` with a bottom line. A skipped step is never a passed step.", "",
            "(c) Sam Leizerman 2026", ""]
    return "\n".join(out)


def check_md(md: str, prose: list[str]) -> None:
    pos = 0
    for p in prose:
        i = md.find(p, pos)
        if i < 0:
            raise SystemExit(f"prose paragraph changed or out of order in MATHIFESTO.md: {p[:60]!r}")
        pos = i + len(p)


# ---------------------------------------------------------------- LaTeX

SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}


def esc(s: str) -> str:
    return "".join(SPECIAL.get(c, c) for c in s)


def tex(prose: list[str], rows: list[list[str]], steps: dict[str, dict[str, object]]) -> str:
    display = (f"\\newfontfamily\\display[Path={DISPLAY_FONT.parent}/]{{{DISPLAY_FONT.name}}}"
               if DISPLAY_FONT.exists() else
               "\\newfontfamily\\display{TeX Gyre Heros Cn}[UprightFont=*-BoldItalic]")
    body: list[str] = []
    for p in prose[1:]:
        if is_heading(p):
            body.append(f"\\mfsection{{{esc(p.rstrip(':'))}}}")
            continue
        body.append(esc(p) + "\n")
        for q in PULL:
            if q in p:
                body.append(f"\\pullquote{{{esc(q)}}}")
    tool_rows = "\n".join(
        f"\\textbf{{{esc(n)}}} & {esc(w)} & \\texttt{{\\small {esc(', '.join(TOOL_STEPS[n]))}}} \\\\" for n, w in rows)
    step_rows = "\n".join(
        f"\\texttt{{\\small {esc(sid)}}} & {esc(str(s.get('group', '')))} & {esc(str(s.get('title', '')))} \\\\"
        for sid, s in steps.items())
    return r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=24mm,top=28mm,bottom=26mm]{geometry}
\usepackage{fontspec,xcolor,graphicx,tikz,eso-pic,titlesec,fancyhdr,booktabs,longtable,array,microtype}
\usepackage[most]{tcolorbox}
\usepackage[hidelinks]{hyperref}
\setmainfont{TeX Gyre Pagella}
\setsansfont{TeX Gyre Heros Cn}
""" + display + r"""
\definecolor{cream}{HTML}{F6EBCF}\definecolor{navy}{HTML}{14284B}\definecolor{red}{HTML}{B3221F}
\definecolor{gold}{HTML}{F2C230}\definecolor{ink}{HTML}{1E1A16}
\pagecolor{cream}\color{ink}
\AddToShipoutPictureBG{\begin{tikzpicture}[remember picture,overlay]
  \draw[red,line width=3pt] ([xshift=9mm,yshift=-9mm]current page.north west) rectangle ([xshift=-9mm,yshift=9mm]current page.south east);
  \draw[navy,line width=0.8pt] ([xshift=11.5mm,yshift=-11.5mm]current page.north west) rectangle ([xshift=-11.5mm,yshift=11.5mm]current page.south east);
\end{tikzpicture}}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\fancyhead[L]{\display\color{red}\small THE ODYSSEY MISSION}
\fancyhead[R]{\sffamily\color{navy}\small MISSION FILE: CUSTODIET SCIENTIAM}
\fancyfoot[C]{\sffamily\color{navy}\small page \thepage\ of an unrepeatable mission}
\newcommand{\mfsection}[1]{\par\bigskip\noindent\colorbox{red}{\parbox{\dimexpr\linewidth-2\fboxsep}{\display\color{cream}\Large\MakeUppercase{#1}}}\par\medskip}
\newcommand{\pullquote}[1]{\begin{tcolorbox}[enhanced,colback=navy,colframe=gold,boxrule=1.2pt,arc=2mm,left=6mm,right=6mm,top=3mm,bottom=3mm]
  \centering\display\color{gold}\large #1\end{tcolorbox}}
\setlength{\parskip}{0.55em}\setlength{\parindent}{0pt}
\begin{document}
\thispagestyle{empty}
\begin{tikzpicture}[remember picture,overlay]
  \fill[navy] (current page.north west) rectangle ([yshift=-31mm]current page.north east);
  \node[anchor=north west,align=left] at ([xshift=16mm,yshift=-6mm]current page.north west)
    {\display\color{gold}\fontsize{30}{32}\selectfont THE ODYSSEY MISSION\\[1mm]
     \color{cream}\large Rigorous Expeditionary Mathematics: the Mathifesto};
  \node[anchor=north,inner sep=0] (poster) at ([yshift=-33mm]current page.north)
    {\includegraphics[width=184mm,height=242mm,keepaspectratio]{""" + str(HERE / "nature_says.png") + r"""}};
  \node[anchor=north east,rotate=-8,draw=red,fill=cream,line width=2pt,inner sep=2.5mm,text=red] at ([xshift=-14mm,yshift=-9mm]current page.north east)
    {\display\large VERIFIED WITHIN SCOPE};
  \node[anchor=north,font=\sffamily\small,text=navy] at ([yshift=-1.5mm]poster.south)
    {\textbf{Crew:} eight billion.\quad \textbf{Rescue vehicle:} none.\quad \textbf{Backup crew:} none.\quad
     \textbf{Classification:} unrepeatable.\quad \textbf{Author:} Sam Leizerman.};
\end{tikzpicture}
\newpage
{\large\itshape """ + esc(prose[0]) + r"""\par}
""" + "\n".join(body) + r"""
\begin{figure}[p]\centering
\makebox[\linewidth]{\includegraphics[width=184mm,height=\textheight,keepaspectratio]{""" + str(HERE / "odyssey_mission_pipeline_2x.png") + r"""}}
\end{figure}
\mfsection{Appendix A: the battery, as built}
Every tool on the poster, and the registered steps that run it. The build refuses to name a step the runner does not have.
{\small\begin{longtable}{>{\raggedright}p{36mm}>{\raggedright}p{76mm}>{\raggedright\arraybackslash}p{40mm}}
\toprule \sffamily\bfseries Tool & \sffamily\bfseries What it checks & \sffamily\bfseries Steps \\ \midrule
""" + tool_rows + r"""
\bottomrule\end{longtable}}
{\small\begin{longtable}{>{\raggedright}p{36mm}>{\raggedright}p{36mm}>{\raggedright\arraybackslash}p{80mm}}
\multicolumn{3}{@{}l}{\normalsize The full registry, in display order:}\\[1mm]
\toprule \sffamily\bfseries Step & \sffamily\bfseries Group & \sffamily\bfseries What it does \\ \midrule
""" + step_rows + r"""
\bottomrule\end{longtable}}
\mfsection{Appendix B: run the salvo yourself}
Source: \url{""" + REPO_URL + r"""}
\begin{tcolorbox}[colback=navy,colframe=navy,fontupper=\ttfamily\color{cream}]
pip install custodiet-scientiam\\
python -m custodes\_cert.runner --ci --report-dir report
\end{tcolorbox}
The runner writes \texttt{report/report.md} with a bottom line. A skipped step is never a passed step.
\par\vfill\begin{center}{\display\color{red}\Large (c) Sam Leizerman 2026}\end{center}
\end{document}
"""


def check_pdf(pdf: Path, prose: list[str]) -> str:
    if not shutil.which("pdftotext"):
        return "PDF word check skipped: pdftotext not installed"
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    txt = re.sub(r"-\n\s*", "", txt)          # rejoin hyphenated line breaks
    word = re.compile(r"[\w’']+")
    words = [w.lower() for w in word.findall(txt)]   # headings are set in capitals; letters must still match
    pos = n = 0
    for p in prose[1:]:
        for w in word.findall(p.rstrip(":")):
            try:
                pos = words.index(w.lower(), pos) + 1
            except ValueError:
                raise SystemExit(f"PDF word check failed at {w!r} in {p[:60]!r}")
            n += 1
    return f"PDF word check: all {n} prose words present in order"


def main() -> int:
    prose, rows, steps = load()
    md = markdown(prose, rows, steps)
    check_md(md, prose)
    (HERE / "MATHIFESTO.md").write_text(md, encoding="utf-8")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "m.tex").write_text(tex(prose, rows, steps), encoding="utf-8")
        for _ in range(2):
            r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", "m.tex"],
                               cwd=d, capture_output=True, text=True)
            if r.returncode:
                print(r.stdout[-3000:])
                return 1
        shutil.copy(Path(d) / "m.pdf", HERE / "MATHIFESTO.pdf")
    print("MATHIFESTO.md: prose verbatim and in order")
    print(check_pdf(HERE / "MATHIFESTO.pdf", prose))
    return 0


if __name__ == "__main__":
    sys.exit(main())
