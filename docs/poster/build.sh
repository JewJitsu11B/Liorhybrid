#!/bin/sh
# Build the poster: three XeLaTeX passes (pass 1 measures the right panel,
# pass 2 lays out the page from it, pass 3 settles the absolute positions).
set -e
cd "$(dirname "$0")"
mkdir -p build
for i in 1 2 3; do
  TEXINPUTS=build:.: xelatex -interaction=nonstopmode -halt-on-error -output-directory=build Rigorous_Curiosity_1.tex > build/pass$i.log 2>&1 || { tail -30 build/pass$i.log; exit 1; }
done
grep "PANEL HEIGHT" build/Rigorous_Curiosity_1.log
cp build/Rigorous_Curiosity_1.pdf .
