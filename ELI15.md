# LIoRHybrid, explained simply

*Informal; no claims. This page explains the ideas. `README.md` and the papers in `docs/` state the
actual results and what backs each one.*

## What this repository is

Three related things live here:

1. **LIoRHybrid**, an experimental AI design built from physics ideas.
2. **Formal papers** (in `docs/` and `canonicalization/`) where the math behind it is checked by
   computer.
3. **Custodiet Scientiam** (in `custodes/`), a system for checking the checkers. It has its own simple
   explainer: `custodes/ELI15.md`.

## The AI idea, in plain words

Most of today's AI language models work like a very large lookup table with attention: for each new
word, they look back at every earlier word and decide which ones matter. It works well, but it is
expensive, and it is hard to say *why* the model did what it did.

LIoRHybrid tries a different picture. Imagine the model's "state of mind" as a field, like the
surface of a pond. New input is a pebble dropped in. Four things shape how the surface changes:

- **Smoothing (the "Hamiltonian").** Nearby parts of the field pull on each other, so ripples
  spread out in an orderly way, the same kind of rule physics uses for waves.
- **Updating on evidence (the "Bayesian" part).** When new evidence arrives, the field shifts toward
  what the evidence supports, the way you change your mind when you learn something.
- **Long memory that fades slowly.** Ordinary memory in simple models fades quickly, like a smell
  that is gone in a minute. Here the past fades more like a habit: recent events matter most, but
  old events never drop to exactly zero. The trick in this repo is computing that long memory
  cheaply, with a small running summary instead of re-reading the whole past every step.
- **Input.** The words or data you feed in.

On top of that, the model *learns its own sense of distance*: which ideas are "close" to each
other. Training then tries to move along the shortest paths in that learned landscape, the way a
ball rolls downhill along the easiest route.

## Why bother?

- **Explainability.** If the parts of the model correspond to things with a physical meaning
  (smoothing, evidence, memory, distance), you can ask which part caused a decision.
- **Speed on long inputs.** The memory trick and the way the field is processed aim to keep the
  cost low as inputs get longer.
- **A test bed.** The same math appears in the author's physics work (see the LiorFresh repository),
  and here it gets used in working code.

## How seriously to take it

This is research code. Some parts are checked by machine-verified proofs and independent
recomputation, many parts are experimental, and the papers say which is which. When a document
here makes a claim, it should say whether it is proved in Lean, computed exactly, estimated
numerically, or not yet checked. If it does not say, treat it as unchecked.

## Where to go next

- `README.md`: install, train, run.
- `docs/paper_standard/PAPER_STANDARD.md`: the rules every paper here follows.
- `custodes/ELI15.md`: the plain-language explainer for the verification system.
