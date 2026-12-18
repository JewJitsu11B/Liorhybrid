#!/usr/bin/env bash
# Build novelty_review.pdf (two lualatex passes for remember-picture overlays) and page previews.
set -eu
cd "$(dirname "$0")"
for i in 1 2; do lualatex -interaction=nonstopmode -halt-on-error novelty_review.tex > build.log 2>&1 || { tail -40 build.log; exit 1; }; done
mkdir -p preview && rm -f preview/*.png && pdftoppm -r 60 -png novelty_review.pdf preview/p
pdfinfo novelty_review.pdf | grep Pages
