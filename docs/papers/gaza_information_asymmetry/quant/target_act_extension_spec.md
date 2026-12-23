# Target/act extension: specification fixed before the sample was drawn (21 December 2026)

Purpose: the pilot's target/act round coded 60 posts per Reddit frame (30 ordinary, up to 30 flagged), too few to
bound a rate of eliminationist posts below about 8%. This extension codes a larger simple random sample.

- Frames: the two filtered Reddit comment frames of `frames.toml`, r/Palestine (P3) and r/Israel (P2), after the
  inclusion rules, whole frame, no classifier cell.
- Design: simple random sample without replacement, 270 posts per frame, seed 20261222, excluding any post whose
  text was coded in the pilot's target/act round (so the extension and the pilot are disjoint).
- Instrument: Section 6 of `codebook.md`, unchanged, including the adjudicator's rulings on target A.
- Coding: two coders blind to frame, id order shuffled across frames, a third adjudicates disputes. Language-model
  coders of one family, so the agreement overstates independence.
- Estimand: share of the frame's posts that are eliminationist (target G with act A3), and share that are armed
  struggle against an armed organization (target O with act A2). Posterior: Jeffreys prior, finite-population
  (beta-binomial for the unsampled remainder), 95% interval.
- Reported whatever the result. No post is added, dropped or recoded after the codes are seen, other than by the
  adjudication rule above.

## Addition: structural pass (fixed 21 December 2026, before any extension codes were seen)

The same 540 posts are coded a second time on nine structural fields (Section 7 of the codebook): the invariant's
three elements (categorical guilt, purification, projection), attributed control, attributed malice, norm suspension,
contempt, a justice/protection veneer flag, and a contested-reading flag. Two coders and a majority rule for any
field they split (a third coder breaks ties). The estimand is the share of each frame's posts carrying each field, with
the veneer flag used to ask whether a structure occurs inside a justice or security framing. Reported for both frames
under one rule. Codes marked contested are reported with and without.

### Amendment (same day, before any structural codes were seen)

Ten structural fields, not nine: the veneer flag V is renamed the sugar flag (justice or protection framing) and an
own-side-exemption field E is added. A derived flag, Spoonful of Sugar, is V together with any of I1, I2, P3 or E,
and is computed, not coded. V posts with none of those are the control.

## Addendum 3 (fixed before coding): register pass

Added on 2026-12-21, before any register code exists. The posts are the 540 already drawn (270 per frame); no
new draw, no post added or dropped. Four features (K1 violence legitimate in itself; K2 abolition of a state,
regime or institution as such, with the entity named; K3 purge of dissent; K4 complicity by non-participation),
each coded twice, literal and harsh (reading of the fixed contested-term list in Section 8 of the codebook).
Two blind coders on the six batches of 90; a third coder settles each split field by majority. Estimator as
before: Jeffreys prior, finite population, per frame. Reported whatever the result, with the literal and the
harsh figure side by side; the harsh figure is an upper bound that needs no judgment of intent. The text of
the features and of the term list is in Section 8 of `codebook.md`. Features are drawn from the
literatures; the pass does not assert that any post or community is communist or anarchist.
