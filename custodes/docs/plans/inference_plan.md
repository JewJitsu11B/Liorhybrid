# *Custodes* for inference: plan

Two inputs:

- the poster *Kan Extensions in Lawvere Metric Spaces*;
- the *General Problem-Solving Framework* diagram, which runs from descriptive to abductive (rules) to abductive (case) to predictive to prescriptive.

The principle is the one used for the mathematics: hypotheses and data come from untrusted producers, and *Custodes* checks only what can be checked.

## What is checkable and what is not

| Stage (framework diagram) | Producer output (untrusted) | What *Custodes* certifies | What it cannot certify |
|---|---|---|---|
| Descriptive: coding, themes | coded observations `(a, f(a))`, codebook, coder labels | data provenance (hashes); agreement statistics (e.g. Cohen's κ) recomputed exactly | that the codes are the right reading of the data |
| Diagnostic, abductive to rules | a hypothesis: a space `X` with an asymmetric cost `d` (setting, situation, self constructs) | Lawvere axioms of `d` (reflexive, triangle); data consistent with *some* nonexpansive model | that `X, d` is the true explanatory structure |
| Diagnostic, abductive to case | element matching, sample to construct | the match table and any monotone score computed from it | "explanatory power" as such |
| Predictive | values at new points `x` | Kan bounds `L(x) ≤ g(x) ≤ U(x)` for every admissible model, with the witnesses attaining them; noise widening by `ε` | the value `g(x)` itself (only its interval) |
| Prescriptive | recommendation | verdict **accept / reject / abstain** against a threshold `τ`. It is sound: no wrong accept or reject under the hypothesis. It is honest: it abstains only when both outcomes are admissible | that the hypothesis was well chosen; stability is not semantic soundness |

Panel 6 of the poster (abduction) and the thematic coding stay producers. The certified content is the interval, the verdict and the stated hypothesis. A rejected hypothesis is reported as such, which is the abductive loop.

## Phases

**I1. General theory (done, this commit).**
- File: `lean/Custodes/Inference/KanBounds.lean`, over Lawvere's `[0, ∞]` (`ℝ≥0∞`, truncated subtraction).
- Theorems: `ext_bounds`, `upper_admissible`, `lower_admissible` (tightness), `upper_stable`, `lower_stable`, `noisy_bounds`, `decide_sound`, `abstain_complete`.
- Independent check: `python/check_kan_bounds.py`, run on random finite asymmetric metrics with infinite distances, using exact arithmetic.

**I2. Finite certificates (next).**
- File: `lean/Custodes/Inference/KanCert.lean`. Data are lists of rationals; distances are a ℚ matrix or `none` for ∞.
- A list certificate is checked by `decide +kernel`. It contains:
  - the metric axioms;
  - consistency of `f`;
  - for each query point `x`, the argmin witness `a⁺` with `U(x) = f(a⁺) + d(a⁺, x)` and every other term at least that value, and the argmax witness `a⁻` for `L(x)`;
  - the verdict.
- Bridge theorem: a passing certificate implies the I1 statements for the embedded `ℝ≥0∞` model, so the verdict carries `decide_sound` and `abstain_complete`.

**I3. Producer and schema.**
- `python/custodes_cert/infer.py` emits `{points, d, observations, eps, queries, tau}` and the certificate.
- The JSON schema sits next to the existing certificate schema.
- CLI: `custodes infer cert.json` prints each verdict with its interval and the theorem it rests on.

**I4. Gates.**
- G5 corruption suite: shift a bound by one ulp of ℚ, move a witness, break the triangle inequality in one entry, flip a verdict, shrink `ε`. Each must be rejected.
- G8 planted fixtures with known verdicts (accept, reject, abstain, inconsistent data) are added to the meta-gate.

**I5. Worked example.**
- The framework diagram end to end, on synthetic coded data. The three constructs (setting, situation, self) are points of `X`; the asymmetric costs `d` are the hypothesis.
- Predict at an unobserved case; triage by threshold.
- Output shows accept, reject and abstain cases, and one hypothesis rejected because the data are inconsistent with it (the abductive revision step).

**I6. Write-up.**
- A section for the explainer, or a separate note following `docs/paper_standard`, with the §8 audit.
- The ledger lists the background assumptions: choice of `d`; validity of coding; that a bounded change in data gives a bounded change in bounds but not a correct model.

## Poster findings (from `check_kan_bounds.py`)

- Panels 1, 2, 4 and 5 are consistent with the theorems. The Lan/Ran naming matches Lawvere's convention, in which colimits in `[0, ∞]` are infima: `Lan = U` (inf formula) and `Ran = L` (sup formula). The `ε`-stability in panel 4 is `upper_stable` / `lower_stable`. The `Lε`, `Uε` formulas are `noisy_bounds`.
- Panel 3, as drawn, cannot be reproduced. Read off the figure, the data are `f(0) = 1` and `f(6) = 3`. Under `d = |s − t|` every admissible extension is 1-Lipschitz, which gives `L(3) = 0` and `U(3) = 4`. The poster shows `1 ≤ g(3) ≤ 5`, and its upper envelope rises with slope 4/3. Either the metric in the figure is not `|s − t|` or the plot is wrong.
- Panel 5 should state the abstention guarantee: it abstains only when both outcomes are admissible (`abstain_complete`, which needs consistent data). Without consistency, `L > U` is possible; that is the signal to reject the hypothesis.
