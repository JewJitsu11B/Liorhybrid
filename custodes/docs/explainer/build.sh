#!/bin/sh
# Build gluing_obstructions.pdf (pdflatex + bibtex, IEEEtran numeric references); aux files removed.
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error gluing_obstructions.tex >/dev/null
bibtex gluing_obstructions >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error gluing_obstructions.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error gluing_obstructions.tex > gluing_obstructions.build.log
grep -i -E "overfull|undefined|multiply defined" gluing_obstructions.build.log || true
rm -f gluing_obstructions.aux gluing_obstructions.log gluing_obstructions.out gluing_obstructions.bbl \
  gluing_obstructions.blg gluing_obstructions.build.log
pdfinfo gluing_obstructions.pdf | grep -E "^(Pages|Title|Author):"
# post-build: a DRAFT-stamped build is filed under docs/drafts/ (group from docs/drafts/groups.toml)
python3 ../../tools/drafts.py register-built gluing_obstructions.tex
