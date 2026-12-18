# Critical Infeasibility: n-Lemmas and the One-State Trilemma

Sam Leizerman · LIOR Research Initiative · ORCID 0009-0000-0133-2291

Published on Zenodo: [doi:10.5281/zenodo.25391995](https://doi.org/10.5281/zenodo.25391995) (18 December 2026). This paper follows on from "Field Theoretic Self-Attention", [doi:10.5281/zenodo.25392026](https://doi.org/10.5281/zenodo.25392026).

| Path | Contents |
|---|---|
| `nlemmas_paper.pdf` | The paper (42 pages; Zenodo: [doi:10.5281/zenodo.25391995](https://doi.org/10.5281/zenodo.25391995)). |
| `cheatsheet/symbol_cheatsheet.pdf` | Every symbol in the paper: how to say it, what it means and where it is defined, plus letters with more than one job. |
| `src/` | `paper.py` builds the paper (reportlab); `figs.py`, `figs_neil.py`, `plots.py` regenerate `src/figs/`. |
| `defs/`, `semigroup/`, `category/`, `games/`, `su3/` | Lean 4 files and Python checks cited in Appendix A (paths there are relative to this folder). |
| `partial_check.py`, `trilemma_test.py` | Further checks cited in Appendix A. |

Citations follow IEEE numeric style (`docs/paper_standard/PAPER_STANDARD.md`, §2 item 5).

## Re-running the checks

Lean (from `canonicalization/lean`, Lean 4 v4.35.0 + Mathlib):

    PATH=$HOME/.elan/bin:$PATH lake env lean ../../docs/paper/nlemmas/defs/NLemma.lean

Do the same for `semigroup/Trilemma.lean`, `category/Binary.lean`, `category/Partial.lean`, `games/Games.lean` and `su3/SU3Closure.lean`. Each must exit 0 with every `#print axioms` contained in {propext, Classical.choice, Quot.sound}.

Python: run `python3 <script>`. Each script prints `PASS=n FAIL=0`.

| Script | Result |
|---|---|
| `su3/su3_closure.py` | PASS 14 / FAIL 0 |
| `partial_check.py` | PASS 4 / FAIL 0 |
| `games/check_games.py` | PASS 30 / FAIL 0 |
| `games/clifford_fermion.py` | PASS 22 / FAIL 0 |
| `semigroup/binary_check.py` | PASS 19 / FAIL 0 |
| `semigroup/continuous_check.py` | PASS 42 / FAIL 0 |
| `category/check_category.py` | PASS 2941 / FAIL 0 |

## Rebuilding the PDFs

    cd src && python3 figs.py && python3 paper.py
    cd ../cheatsheet && python3 cheatsheet.py
