# Lior Theory

"Lior Theory: A Closed Field Theory of Matter, Quanta, Gauge Fields, Gravity and Memory", Sam Leizerman, 26 December 2026,
68 pages, with a supplement on scripts and readers. DOI reserved: 10.5281/zenodo.25674081 (it resolves once the
Zenodo record is published).

The paper derives the kinematics of the closure `J J†`, the step from the accumulation law to a massive wave and a
first-order pair, and field equations for matter, links and coframe from one action. Theorem 35 obtains that action
from closure conditions. Part IV treats composed systems: attention in language models, and societies that decide.

## What is verified

- Every numbered result has a Lean 4 proof of its statement or main content. Table 8 of the paper says for each result
  what Lean covers and what it leaves out; many statements are formalized on one chart.
- Every cited Lean theorem was run through Custodiet at commit `8c0143913632`. The five checks that apply (source text,
  axioms, replay, names, versions) passed for both libraries, without a finding.

| | Library of this paper | Older library `CalChecks` |
|---|---|---|
| Cited names | 141 | 63 |
| Source files | 480 | 25, and one file of examples |
| Declarations, with all that is used | 100,249 | 75,699 |
| Accepted by the kernel of Lean and by nanoda | all, checked in full | 2,281 anew, 73,418 by stored signed certificates |
| Axioms | `propext`, `Classical.choice`, `Quot.sound` | the same three |

- That a Lean statement says what the text says was compared by readers, not by a program.

## Files

- `Lior_Theory.pdf`, `Lior_Theory_Supplement.pdf`
- `Lior_Theory_source.zip`: LaTeX source, figures, scripts with their outputs, `fingerprints.json`.
  Build `paper.tex` first; `supplement.tex` takes its reference numbers from it.
- `Lior_Theory_lean.zip`: two Lake projects, `library/` and `older/`, for Lean 4.35.0 and Mathlib v4.35.0, with the
  registered statements of the cited names. `lake exe cache get`, then `lake build` in `library/` and `lake build CalChecks CalWitness` in `older/`.
- `certificates/`: the two signed records, compressed with xz, their signatures, and the reports of the checks, in
  which the home folder of the machine is written `~`.
- `SHA256SUMS`

## Checking a signature

The public keys are in `custodes/keys/allowed_signers`. From this folder:

```bash
xz -dk certificates/library.jsonl.xz
ssh-keygen -Y verify -f ../../../keys/allowed_signers -I battery@custodes -n custodes.declcert/1 \
  -s certificates/library.jsonl.sig < certificates/library.jsonl
```

The same with `older` in place of `library`.
