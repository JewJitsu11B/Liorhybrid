"""Render a plain Markdown document (headings, paragraphs, lists, tables, code, links, bold, italic, inline
code, rules) to PDF through pdflatex. Used for docs/SELFTEST.pdf and ELI15.pdf.

Usage: python md2pdf.py IN.md OUT.pdf "Title for the PDF metadata"
Needs markdown-it-py and pdflatex.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token

SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}", "<": r"\textless{}", ">": r"\textgreater{}"}
UNI = {"ℚ": r"$\mathbb{Q}$", "∀": r"$\forall$", "≤": r"$\le$", "≥": r"$\ge$", "×": r"$\times$", "→": r"$\to$",
       "“": "``", "”": "''", "’": "'", "‘": "`", "…": "...", "é": r"\'e"}


def esc(s: str) -> str:
    out = "".join(SPECIAL.get(c, c) for c in s)
    for a, b in UNI.items():
        out = out.replace(a, b)
    return out


def esc_tt(s: str) -> str:
    return esc(s).replace("'", r"\textquotesingle{}").replace("-", "-{}")


def inline(tokens: list[Token] | None) -> str:
    if tokens is None:   # an inline token always has children; fail as iterating None would
        raise TypeError("inline token without children")
    out: list[str] = []
    for t in tokens:
        if t.type == "text":
            out.append(esc(t.content))
        elif t.type == "code_inline":
            out.append(r"\texttt{" + esc_tt(t.content) + "}")
        elif t.type == "strong_open":
            out.append(r"\textbf{")
        elif t.type == "em_open":
            out.append(r"\emph{")
        elif t.type in ("strong_close", "em_close", "link_close"):
            out.append("}")
        elif t.type == "link_open":
            href = str(t.attrs.get("href", ""))   # attrs values are str | int | float; href is a str
            out.append(r"\href{" + href.replace("#", r"\#").replace("%", r"\%") + "}{")
        elif t.type in ("softbreak",):
            out.append(" ")
        elif t.type == "hardbreak":
            out.append(r"\\")
    return "".join(out)


def convert(md: str, title: str) -> str:
    toks = MarkdownIt("commonmark").enable("table").parse(md)
    out: list[str] = []
    i = 0
    lists: list[str] = []
    first_h1 = True
    row: list[str] = []
    rows: list[list[str]] = []
    while i < len(toks):
        t = toks[i]
        if t.type == "heading_open":
            lvl = int(t.tag[1])
            text = inline(toks[i + 1].children)
            if lvl == 1 and first_h1:
                out.append(r"{\LARGE\bfseries " + text + r"}\par\medskip\hrule\medskip")
                first_h1 = False
            else:
                out.append([r"\section*{", r"\section*{", r"\subsection*{", r"\subsubsection*{"][min(lvl, 4) - 1] + text + "}")
            i += 3
            continue
        if t.type == "paragraph_open":
            out.append(inline(toks[i + 1].children) + ("" if lists else "\n"))
            i += 3
            continue
        if t.type in ("bullet_list_open", "ordered_list_open"):
            env = "itemize" if t.type == "bullet_list_open" else "enumerate"
            lists.append(env)
            out.append(r"\begin{" + env + r"}[leftmargin=1.6em,itemsep=2pt]")
        elif t.type in ("bullet_list_close", "ordered_list_close"):
            out.append(r"\end{" + lists.pop() + "}\n")
        elif t.type == "list_item_open":
            out.append(r"\item ")
        elif t.type in ("fence", "code_block"):
            out.append(r"\begin{lstlisting}" + "\n" + t.content.rstrip("\n") + "\n" + r"\end{lstlisting}")
        elif t.type == "hr":
            out.append(r"\medskip\noindent\rule{\linewidth}{0.4pt}\medskip" + "\n")
        elif t.type == "table_open":
            rows = []
        elif t.type == "tr_open":
            row = []
        elif t.type in ("th_open", "td_open"):
            row.append(inline(toks[i + 1].children) if toks[i + 1].type == "inline" else "")
            i += 3 if toks[i + 1].type == "inline" else 2
            continue
        elif t.type == "tr_close":
            rows.append(row)
        elif t.type == "table_close":
            n = len(rows[0])
            longest = [max(len(re.sub(r"\\[a-z]+\{|[{}]", "", r[c])) for r in rows) for c in range(n)]
            tot = sum(min(x, 60) for x in longest) or 1
            spec = "".join(r"p{%.3f\linewidth}" % (0.94 * min(x, 60) / tot) if tot > 70 else "l" for x in longest)
            out.append(r"\begin{center}\small\begin{longtable}{@{}" + spec + r"@{}}\toprule")
            out.append(" & ".join(r"\textbf{" + c + "}" for c in rows[0]) + r"\\\midrule\endhead")
            for r in rows[1:]:
                out.append(" & ".join(r) + r"\\")
            out.append(r"\bottomrule\end{longtable}\end{center}")
        i += 1
    body = "\n".join(out)
    return r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=2.2cm]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{microtype}\usepackage{amssymb}
\usepackage{booktabs,longtable,array,enumitem,listings,xcolor}
\usepackage[hidelinks]{hyperref}
\pdfinfoomitdate=1 \pdftrailerid{}
\hypersetup{pdftitle={""" + title + r"""}}
\lstset{basicstyle=\ttfamily\small,backgroundcolor=\color{black!4},frame=single,rulecolor=\color{black!15},
  breaklines=true,columns=fullflexible,keepspaces=true,upquote=true,xleftmargin=4pt,xrightmargin=4pt}
\setlength{\parindent}{0pt}\setlength{\parskip}{0.55em}
\begin{document}
""" + body + "\n\\end{document}\n"


def main() -> None:
    src, dst, title = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    tex = convert(src.read_text(encoding="utf-8"), title)
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "doc.tex").write_text(tex, encoding="utf-8")
        for _ in range(2):
            p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"], cwd=d,
                               capture_output=True, text=True)
            if p.returncode:
                print(p.stdout[-3000:])
                sys.exit(1)
        dst.write_bytes((Path(d) / "doc.pdf").read_bytes())
    print("wrote", dst)


if __name__ == "__main__":
    main()
