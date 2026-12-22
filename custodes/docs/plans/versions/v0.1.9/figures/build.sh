#!/bin/bash
# Build the v0.1.9 plan's figures and PDF from the repository (run from anywhere).
#   bash docs/plans/versions/v0.1.9/figures/build.sh [OUT.pdf]
# Runs pandoc inside this folder, since LaTeX resolves \input and \includegraphics against the working folder.
# Needs python3, graphviz (dot), pandoc and lualatex with pgfplots. Exit 2 when the step table and the
# dependency graph disagree (figs.py check), before anything is built.
set -eu
F=$(cd "$(dirname "$0")" && pwd)
PLAN=$F/../../../V0.1.9_PLAN.md
OUT=${1:-/tmp/V0.1.9_PLAN.pdf}
python3 "$F/figs.py" "$PLAN" "$F"
dot -Tpdf "$F/dag.dot" -o "$F/dag.pdf"
HDR=$(mktemp --suffix=.tex)
cat > "$HDR" <<'EOF'
\usepackage{pgfplots}\pgfplotsset{compat=1.18}\usetikzlibrary{patterns}
\definecolor{s1}{HTML}{257DE0}\definecolor{s2}{HTML}{F47230}
\usepackage{graphicx}\usepackage{eso-pic}
\AddToShipoutPictureFG{\begin{tikzpicture}[remember picture,overlay]\node[rotate=55,text=red,opacity=0.18,align=center,font=\bfseries\sffamily] at (current page.center) {\fontsize{100}{100}\selectfont DRAFT\\[6pt]\fontsize{26}{26}\selectfont pending audits and checks};\end{tikzpicture}}
EOF
cd "$F" && pandoc "$PLAN" -o "$OUT" --pdf-engine=lualatex -H "$HDR" --resource-path="$F" -V geometry:margin=0.7in -V fontsize=10pt
rm -f "$HDR"
echo "built $OUT"
