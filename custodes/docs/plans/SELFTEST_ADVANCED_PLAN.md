# Plan: advanced self-test (`custodiet selftest --advanced`), rev. 2

Goal: an A/B test of `docs/explainer/gluing_obstructions.tex` (rev. 9, "Keeping global obstructions out of
local proofs") in full. Every checkable claim is run against the repository (A), and every check that
backs a claim is shown to fail on a planted fault, for the right reason (B). Anything that does not behave
as designed is reported with where and why. The test never edits the paper or any source file; it
reports mismatches for a person to fix.

Rev. 2 incorporates an independent audit of rev. 1 (findings verified before adopting; see section 9).

## 0. Principles

1. **Every claim, both directions.** A claim with no B case is reported as "A only". A B case counts only
   if it is caught for its stated reason: an expected substring in the output, a named FAIL line with
   `PASS=n FAIL=k`, k >= 1. A crash or a parse error is never a catch.
2. **Coverage is enforced.** Every `\lean{}` tag, every number and every claim-bearing sentence of the
   paper body is either mapped to a manifest entry or explicitly classified (background, trusted,
   not-a-claim). Unmapped items fail the run.
3. **Numbers are read from the paper, never stored.** A manifest entry holds a snippet that locates the
   claim; the test reads the number out of the paper and compares it with the recomputed value.
4. **Statement fidelity is not tested.** For a cited Lean name, the test checks existence, kernel
   checking, axioms, fingerprint and satisfiability witness. Whether the statement means what the prose
   says is the paper's own "statement fidelity" trusted row; the report says so for every tag.
5. **Never edit originals.** All B mutations happen in an overlay checkout (section 2). Before and after
   snapshots of the source tree must be identical.
6. **Fail closed.** Missing tools and timeouts are problems. Skips are listed with reasons and make the
   exit code nonzero.
7. **Resources.** 40 GB memory cap; at most 24 jobs (this test only); Lake-sharing steps serialized;
   PATH pinned to the 3.14t venv (`~/.venvs/custodes`), so gates and scripts never pick up another
   Python; peak memory and wall time recorded per step.

## 1. Inputs and parsing

- **Tags**: reuse G4's parser (`TAG` in `gates/g4_registry.py`: comment lines skipped, Greek suffixes,
  `\_` unescaped). Expected now: 103 tags (83 Custodes, 20 PhysCheck), matching the paper's 80 + 23.
- **Numbers**: a LaTeX-aware tokenizer over the body and the `\input` figure files (fig_torus.tex holds
  the x, y Wilson values). It skips command arguments that are not prose (`\cite`, `\label`, `\ref`,
  `\href` targets, `\lean`, `\code`, lengths such as `p{2.5cm}`, `\vspace`, `\LTpre`, colour and box
  options) and math notation that is not a quantity (superscripts and subscripts as in H^1, delta_0,
  SU(2), Z_6, S^15, G0..G8 names). Numbers inside a mapped snippet's span are covered by that entry.
- **Sentences**: every sentence in the body is hashed. Each hash is mapped to a manifest entry or
  classified (background / trusted / explanatory / not-a-claim). A new or changed sentence is reported
  as uncovered: this catches qualitative claims (abstain semantics, noise widening) that have no number.
- **Snippets**: whitespace-normalized; unique in the file (checked); each contains the number it backs.
  Duplicated numbers (359,539; 89/80; 1.11 and 3.41) get one entry per occurrence.
- **Pages**: not stored. The report gives the section heading the snippet sits under.

## 2. The overlay checkout (how B mutations run without touching originals)

The gates locate the checkout from their own path (`gates/common.py`: `CUSTODES = parent of gates/`,
`WORK = CUSTODES/.work`), G4 globs the paper relative to the target root, and the physcheck delegate
must cover the same resolved paper. So each B run gets an overlay directory:

- real copies of what the mutation touches (`gates/`, `docs/explainer/`, `targets/`, `registry/`, the one
  data file or Lean module being mutated, `python/`);
- symlinks for everything heavy and untouched (`lean/.lake`, `physcheck/.lake`, the rest of `lean/`);
- `physcheck/` as a real directory with symlinked `.lake`, so `../docs` resolves inside the overlay;
- its own `.work`.

Lean modules are never rebuilt in place: a kernel mutant is a new file compiled with
`lake env lean <file>` against the built oleans, so nothing is written to `lean/.lake`.

## 3. Claim kinds

| kind | examples | A | B |
|---|---|---|---|
| `lean` | the 103 tags | in the environment; axioms within the standard three; G4 fingerprint and witness pass (G4 on the real targets, custodes plus physcheck) | overlay paper: a tag renamed (expect `unresolved`, not "stale"); a short suffix made to match two declarations where one exists (expect `ambiguous`); overlay registry: one fingerprint changed (expect the drift message) |
| `count` | per-script counts | each count is tied to a script by an explicit partition (section 4); run the script, compare `PASS=` with the paper | data mutant (scripts that read Lean data) or code mutant (scripts that do not): the script must report FAIL with a named line |
| `total` | 1,121; 2,068 = 2030 + 38; 10,878 = 74 + 4598 + 6206; 155 = 47 + 108; 187 = 176 + 11 (Cadabra); 14,767; 359,539 = 255,831 + 101,692 + 2,016; 80; 23; 121 | recompute from the partition and from the tag lists; 121 from a G4 run on liorhybrid, not from registry rows | covered by the component B cases; the comparator itself gets one B test per type |
| `value` | dim H1 1, 0, 0, 2; Wilson loops -14/25, 2, 6/5; NIE [89/80, 273/80]; [4.6625, 6.35], [2.9375, 3.55]; (5 +- 12i)/13; CP2 pairing -1; HP2 f-vector; sedenion zero divisor; Figure 1 and 4 values | recompute exactly from the Lean data or the script's own output | data mutant changes the recomputed value; mismatch reported |
| `structure` | cover sizes 3; 6, 12, 8; 7, 21, 14; RP2 6/15/10; refinements 42/126/84 and 26/72/48; CP2 9 vertices, 36 facets; HP2 490 facets, 4,410 face terms, 70 chunks of 7, groups Z in degrees 0, 4, 8; S3 3 classes, 7,776 cocycles, 8 classes; instances 300, 400, 200, 400 and 104 / 74 / 837 | read from the Lean sources or the script output (check_verdicts' `instances:` line) | data mutant |
| `kernel_negative` | "doubling one witness matrix makes each of the four H1 certificates fail, as a kernel theorem"; "a wrong answer is rejected" | the negative theorems exist and are checked | kernel mutants via `lake env lean`, one per certificate family: H1 gluing, Smith, RP2 simplicial, refinement (circle), nonabelian holonomy, marginal Farkas, CP2 degree, HP2 chunk (mandatory, serialized, about 9 GB). The expected message is the kernel's `decide` failure. Kan bounds have no witness: a mutated general statement fails in the elaborator, and that message is what is expected |
| `gate` | each clause of the gate table (G0 to G8), fail-closed exit codes, undeclared gates reported as skipped | every gate on the real targets (custodes, physcheck, liorhybrid: the host repository is always present here); G0 on all fixtures | per-clause sabotage in an overlay with a one-gate `gates.toml`: G0 must fail naming that gate. Every clause must map to a fixture. Clauses with no fixture (G2: `partial`, `extern`, `unsafe`) are reported as findings, and fixtures are added for them |
| `cli` | "cert validate checks format and checksum; cert check reports the declaration and axioms; exit 0/1/2; JSON; validation needs nothing else installed" | run the commands, including in a clean venv with no checkout | the basic self-test's corruption suite with the kernel layer |
| `version` | Lean v4.35.0, Mathlib 56a0058, Physlib 8c87bdf, lean4export 3.1.0, nanoda 0.4.19, SymPy 1.14.0, Cadabra2 2.4.5, python-flint 0.9.0, Hypothesis 6.173.2; "three Lean 4 projects at v4.35.0"; "the certificate library does not depend on Physlib"; rev. 8 commit 62c0d633b364 | compare with lean-toolchain, the lake manifests, the installed tools, the venv, git | none possible for tool versions that are not pinned. The report flags any version the paper presents as pinned that no gate enforces (lean4export: G3 checks only format 3.x; since v0.1.8.1 step 8 the preflight pins `leanexport` by hash in `gates/replay/binaries.toml`, so the claim holds by that pin) |
| `measured` | 6 s for 4x4; 5 to 7.5 min for 128x128; under two minutes for 18,682 declarations; 9 GB per HP2 module; 4.6 GB CP2 peak | measure (18,682 from G3's output exactly; times and memory with a stated tolerance) or classify as "historical record of another machine" | none: measurements are reported, not judged against B |
| `background`, `trusted`, `explanatory` | Leray, Hurwitz, Adams, Gorodkov, Tsirelson, surface classification; the ledger rows; plain-language summaries | none | none; counted in coverage |

## 4. Script-to-claim partition

An explicit table in the manifest: each `check_*.py` and `cadabra/run.sh` mapped to the totals it
contributes to, plus a "not in any total" list (check_algebra, check_certs, check_generated, check_posters,
check_explainer_figs, check_inference_figs), each with the reason. The partition is itself checked: every
script appears exactly once.

Cadabra runs through `cadabra/run.sh` (Python 3.12, its own sympy in `cadabra/.py312`, installed by
`tools/setup_env.sh`); the test refuses to let run.sh install anything (no network writes).

B mutants by script type:
- reads Lean data (gluing, refine, rp2_simplicial, hp2_sparse, projplanes, nonabelian*, sm_hypercharge,
  goodness, smith's Lean part): one value changed in an overlay copy of the data, syntax preserved;
- reads no Lean data (kan_bounds, verdicts, hurwitz, marginal, mediation_example, smith's random part):
  a code mutant in an overlay copy, e.g. truncated subtraction made plain subtraction, the consistency
  inequality reversed, the octonion product's sign flipped. Each must make the script FAIL with a named line.

## 5. Steps of a run

1. **Preflight** (exit 2 on failure): checkout, Lean built, physcheck built, venv is 3.14t with the GIL off
   and the pins of `targets/custodes.toml`, PATH pinned to it, tools present (leanexport, leanchecker,
   nanoda_bin, cadabra2).
2. **Timing dry run** of each heavy step, recorded; the first full run establishes the reference times.
3. **Coverage scan** (tags, numbers, sentences, snippet uniqueness, partition).
4. **A side.** Gates on the three targets, then G0. Scripts in parallel (independent, no Lake). Lake-sharing
   steps (G2, G4, kernel mutants) serialized.
5. **B side.** Overlay mutations: paper, registry, data, code, kernel, gate sabotage.
6. **Snapshot comparison**: hashes of every tracked and ignored source file under `custodes/`, before
   and after. Excluded and stated: `.work`, `.lake`, `.hypothesis`, `cadabra/.py312`, `__pycache__`.
7. **Report**: `custodiet-selftest-advanced-report.md` and `.json`. Bottom line first; a table of every
   claim (section, claim, A, B, status); where and why for every problem; coverage counts by class;
   findings about the paper (wrong number, unpinned version presented as pinned, stale command name);
   times and peak memory.

## 6. Exit codes

- 0: every claim held, every B case caught for its stated reason, coverage complete, nothing skipped.
- 1: a test result failed (claim, B case, coverage, snapshot).
- 2: preflight failed (setup error).
- 3: everything that ran passed, but something was skipped (PASS-WITH-SKIPS). Nonzero, so a release
  pipeline treats it as not passing.

## 7. Where the code goes

- `python/custodes_cert/selftest.py`: `--advanced` finds the checkout and runs
  `<checkout>/tools/selftest_advanced.py` with the venv's Python.
- `tools/selftest_advanced.py` (driver), `tools/selftest_overlay.py` (overlay builder),
  `docs/explainer/claims.toml` (manifest and partition).
- New G2 fixtures for `partial`, `extern`, `unsafe` (`gates/fixtures/g2/fail_partial`, `fail_extern`,
  `fail_unsafe`) if G2 rejects them; if it does not, that is reported as a gate bug, not papered over.
- `docs/SELFTEST.md`: "Advanced self-test" section, plain English first. README pointer.

## 8. Build order

1. Parsers and coverage scan, with the paper as it is; tune the not-a-claim rules until every remaining
   item is a real claim.
2. Manifest and partition.
3. A side.
4. Overlay builder, then B side family by family.
5. Report; docs; a full run; then a run with a deliberately broken repo (one planted fault per family) to
   confirm the test fails where it should.

## 9. Audit record (rev. 1 to rev. 2)

Adopted, after checking against the repo: tag count is 103 (rev. 1 said 104: it counted a commented
example); the gates resolve the checkout from their own path, so copies need an overlay; G2 has no
fixtures for `partial`, `extern`, `unsafe`; most paper counts are sums across scripts, so a partition is
needed; scripts without Lean data need code mutants; kernel mutants must not copy `.lake`; Lake-sharing
steps cannot run in parallel; PASS-WITH-SKIPS needs a nonzero exit code; the guard must be LaTeX-aware
and must also cover sentences; performance figures need their own kind; lean4export's version is not
gate-enforced; the selftest module path is `python/custodes_cert/selftest.py`; the liorhybrid host is
always present in this layout.
