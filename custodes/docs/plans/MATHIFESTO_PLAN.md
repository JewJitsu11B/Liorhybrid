# Plan: Odyssey Mission poster corrections and the Mathifesto

Built since: the Mathifesto is in `docs/mathifesto/` (MATHIFESTO.md and MATHIFESTO.pdf). The plan below is kept
as written.

Status: draft for Sam's approval, 2026-12-15. Nothing below has started. Runs alongside wave 3: every file
here is new and under `docs/mathifesto/`, so no agent touches a file the wave 3 agents own.

## Decisions (answered by Sam, 2026-12-15)

- D1: add a Cadabra step (one more wave 3 agent), so all 14 poster tools are true.
- D3: 2x with an ML upscaler; Sam gave permission to download it. Installed in its OWN venv
  (`~/.venvs/upscale`), never in `~/.venvs/custodes` or miniforge3; the model file's source and sha256 are
  recorded in the region log.
- D4: `custodes/docs/mathifesto/`.
- D5: leave the two trailing note lines out.
- D2 (not asked): the recommendation stands; the poster keeps 14 tools, the Mathifesto table lists Clippy.

## Change 2 (Sam, 2026-12-15): expand the poster; add a pipeline poster

**A, expanded.** The Odyssey Mission poster grows to carry the full toolchain, as the project runs it:
the 14 rows plus **pytest** (the test runner every Python check goes through) and **Clippy** (the Rust
implementation's lints): 16 rows. The poster is lengthened, not squeezed: the band holding the toolchain,
salvo and "what it means" panels is extended downward by the height of the new rows, and everything below
it moves down unchanged. The new strip is built from the panels' own texture (procedural extension of flat
panel and paper areas, which is exact and controllable), not repainted art. Text sheet gets the two rows.

**C, new: the verification pipeline poster**, same aesthetic (1950s/60s space-age poster, distressed paper,
navy, red, cream and yellow, spray-paint peace signs, flowers), mapping the pipeline exactly as steps.toml
and the runner define it:

- Launch pad: untrusted producers emit certificates.
- Stage 1, proof checks: the Lean 4 kernel and the gates, G0 (tests the gates, runs first) to G8 (each tool
  stayed in its declared scope), as renumbered in rev. 11.
- Stage 2, re-checks: the Python re-check scripts under pytest, with Hypothesis and SymPy.
- Stage 3, independent systems: Z3, python-flint/Arb, SageMath, Cadabra, each in its own process.
- Stage 4, code quality: mypy, Pyright, Beartype, jaxtyping, Pint, CrossHair, Mutmut, Clippy.
- Stage 5, self-tests: wrong certificates must be refused, true ones accepted.
- Mission control: every tool step writes a scope certificate that G8 checks; overrides are signed into a
  hash-chained log; skipped is never passed.
- Splash-down: "Reality is the referee." Mathematical verification is not empirical validation.

Method: the art (figures, rocket, sky, textures, frames) is generated locally by an image model with
prompts that ask for no lettering at all; every word, number and the pipeline diagram are typeset by code and
composited, then given the same grain and wear. Steps: C0 a layout wireframe (text and boxes only) for
Sam's approval; C1 art candidates, several seeds per element, Sam picks; C2 composite; C3 Sam signs off.
No real people are depicted.

Model: FLUX.1 [schnell] (Apache 2.0, no sign-in), run on the RTX 4090 in its own venv `~/.venvs/imagegen`;
source URLs, revisions and sha256 recorded. Sam gave permission to download.

## Decisions as first posed

| # | question | recommendation |
|---|---|---|
| D1 | Cadabra is on the poster but no step runs it (installed, never wired in). | Add a Cadabra step (tensor identity cross-check), so the poster's 14 tools are all true. Else the poster says "Cadabra (planned)". |
| D2 | Clippy (Rust lints) runs in the project but is not on the poster. | Leave the poster at 14 Python/Lean tools; the Mathifesto table lists Clippy as the Rust implementation's check. |
| D3 | Output size. Small text is about 10 px tall at the poster's native 1320 x 1493. | Repaint at 2x (2640 x 2986): art upscaled with Lanczos (no ML upscaler is installed; installing one is a download and needs your OK), new text set at full sharpness. |
| D4 | Where the Mathifesto lives. | `custodes/docs/mathifesto/` (ships with the public mirror), linked from the README. |
| D5 | The pasted text ends with two lines that read like notes ("Sun Tzu, Rambam, Sisko, rabbi sacks, Chaos Actual, Kranz, LeMessurier, and Henry McCord round table discussion" and "30 best silvery barbs"). | Ask: body, an appendix of future pieces, or drop. |

Your prose is not edited. Anything I would change (typos, capitals such as "rabbi sacks") goes to you as a
list; only what you approve is applied.

## Part A: poster (image 2) corrections

What "pixel level" means here: the poster is a generated raster. Faces, flags, flowers and the capsule are
not touched. Only the text panels are repainted: old text removed, background texture rebuilt, correct text
set in matched type and colour, then the same grain and wear applied so it does not look pasted on.

**Step A0 (me): the text sheet.** `docs/mathifesto/poster_text.toml`, the single source of truth for every
word on the poster, taken from the project (steps.toml, the tool docs), not from the garbled image. You
approve it before anyone paints. It covers:

| region | what is wrong now | source of the corrected text |
|---|---|---|
| R1 Toolchain table (14 rows) | most descriptions garbled; "PhysLean" | tool list and one-line roles from steps.toml and TOOLS_AND_RUNNER_PLAN.md; "Physlib" |
| R2 "What it means for a paper" | subtitle and several cells garbled; assurance levels must match what the battery really establishes | the validity dimensions as the project states them; "Requires observation" kept for empirical validity |
| R3 Mission assurance (scope, coverage, strength, limits) | garbled words in all four lines | rewritten from the project's own scope/coverage/limits wording |
| R4 Mission philosophy | "eight billion souls aboard. No rescue vehicle. No backup crew. No second spacecraft." garbled | your text, verbatim |
| R5 The upshot | "adversarial examination", "mathematical validity" garbled | as above |
| R6 Salvo panel | "CATEGOCIALLY"; garbled Pauli identities | "CATEGORICALLY"; sigma_x sigma_y = i sigma_z, sigma_i sigma_j = delta_ij I + i epsilon_ijk sigma_k, the Dirac equation |
| R7 Header equations | check only; repaint if any glyph is wrong | same identities |
| R8 Bottom banner | reads "THE ABILITY TO FAIL IS A NECESSITY"; your text says "to fail safely" | your text |
| R9 Toolchain title | uses an em dash | a colon (house style), unless you prefer the dash |

**Step A1: region painters, in parallel (one agent per region, at most 6, 2 threads each).** Each owns one
region and writes only its own layer: `docs/mathifesto/_work/R<n>.png` (transparent outside its mask) plus
`R<n>.json` (mask box, fonts, colours sampled, steps taken). Method per region:
1. Mask the text; rebuild the background from clean neighbouring texture (OpenCV inpainting if installed,
   else patch cloning with Pillow).
2. Set the approved text: fonts chosen to match (condensed sans for tables, heavy italic display for
   headings), colours sampled from the original strokes, same alignment and line spacing.
3. Re-apply grain, ink spread and wear sampled from the untouched art.

**Step A2 (me): composite and check.** Layers composited in a fixed order onto the base; acceptance:
- every pixel outside the union of the masks is unchanged (checked numerically at native size);
- OCR of each region (tesseract, if installed; else my reading of 3x crops) equals the text sheet exactly;
- a contact sheet (before/after crop per region) for your sign-off. Nothing is final until you approve it.
Output: `docs/mathifesto/odyssey_mission.png` (2x) and a native-size copy.

## Part B: the Mathifesto (README in Markdown and PDF)

`docs/mathifesto/MATHIFESTO.md` and `MATHIFESTO.pdf`:
1. Title, acknowledgement and the post: your text, verbatim, with only the corrections you approve.
2. The two posters ("I don't get to decide what nature says" and the corrected Odyssey Mission).
3. "The battery, as built": a table generated from steps.toml (tool, pinned version, what it checks, the
   step that runs it, and its status), so "fourteen complementary verification tools" points at evidence a
   reader can rerun (`custodiet run`). Clippy listed as the Rust implementation's check (D2).
4. A short link back to the repository and how to run the battery.

PDF built with the repo's own `tools/md2pdf.py`, images embedded. Acceptance: a text diff of the prose
against your paste is empty (apart from approved fixes); every image present; links resolve; no em dashes or
emojis added by me; the PDF's first page checked by eye before sending. Then README.md gets one line linking it.

## Order and size

1. You answer D1 to D5 and approve the text sheet (A0).
2. A1 painters run (up to 6 agents) while wave 3 finishes; if D1 is "add a Cadabra step", that is one more
   agent in wave 3.
3. A2 composite, your sign-off on the contact sheet.
4. Part B: one writer agent (it needs the final poster), then the PDF, then your read-through.
Nothing is committed or pushed until you say so.

## Part B build notes (2026-12-15, in progress)

- Source of truth for the prose: `docs/mathifesto/prose_verbatim.md` (Sam's text exactly as pasted, minus the two
  trailing note lines). Never edited; the build asserts every paragraph appears unchanged and in order.
- Sam: "make it look like an irreverent but professional report to fit the image vibe". Build with lualatex +
  fontspec (tools/md2pdf.py cannot do images or styling): cream page, navy/red/yellow palette, headings in Franklin
  Gothic Heavy Italic (/mnt/c/Windows/Fonts/FRAHVIT.TTF, fallback TeX Gyre Heros Cn bold italic), body TeX Gyre
  Pagella, report chrome (mission-file cover, pull quotes taken only from Sam's own lines), appendices: the battery as
  built (16 poster tools mapped to step ids, generated and validated from steps.toml), both posters (nature_says, and
  the Odyssey poster with the pipeline band), how to reproduce, repo link https://github.com/JewJitsu11B/custodiet-scientiam.
- Typo/fact proposals for Sam (not applied): "head headfirst" (double "head"); "fourteen complementary verification
  tools" (the battery is now 16).
- Sam approved the corrections (2026-12-15, "And make corrections"): "head headfirst" -> "go headfirst";
  "fourteen complementary verification tools" -> "sixteen". Applied to prose_verbatim.md; no other wording changed.
- Pipeline band R10 APPROVED by Sam (2026-12-15): G0 is the start, then the paper; navy arrows for the loops
  (G0 checks itself; G0 tests G1..G8 before any paper is read; the battery checks its own code; FAIL returns
  to the paper). Drawn by _work/PC/scripts/pc_band2.py. The G0..G8 labels match the repo only after the
  rename in v0.1.5.
