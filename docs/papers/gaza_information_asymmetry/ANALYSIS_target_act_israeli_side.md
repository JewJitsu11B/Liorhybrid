# Exploratory target/act coding of the pilot sample, Israeli side first

Status: exploratory, language-model coders, counts only. Not in the paper. Raw per-post codes stay in the
private working area; this note and `quant/results/target_act_exploratory.json` hold aggregates only.

## What was run

The 294 posts already coded for T1-T6 (five strata of round 1 plus the Israeli-media stratum of round 2)
were coded again on the **target** and **act** axes of the codebook, Section 6. Two coders worked blind
and independently (new opaque ids, shuffled order, no stratum or earlier code visible), and a third coder
decided the 78 posts on which they differed in any field, seeing the two codes in random order. All three
are language models of one family, as in the pilot. Native-speaker coding is still required before any
substantive use.

Agreement before adjudication: target 73.8% (kappa 0.60), act 90.5% (kappa 0.82). The act axis is
reliable by the pilot's own bar; the target axis is only moderate, and most of the disagreement is between
G, O, L and A, the very boundary the codebook flags as open (a state or territory named by its place
name). Treat every target-specific number below as provisional.

Estimates use the pilot's estimator unchanged: finite-population Beta-binomial posterior per sampling cell
with the Jeffreys prior, exact convolution over cells, equal-tailed 95% interval.

## The Israeli side

Coded posts, then the flags with posterior mean and 95% interval for the share of the stratum's filtered
frame. G is a group as a whole, O an armed organization or fighters, L a government or leadership, N none,
A ambiguous.

| Stratum (n coded) | Targets (G / O / L / N / A) | Acts (A0 / A1 / A2 / A3) | Eliminationist (A3 and G): coded, mean [95%] | Armed struggle against an organization (A2 and O): coded, mean [95%] |
|---|---|---|---|---|
| Right-wing Israeli Telegram (60) | 7 / 6 / 6 / 40 / 1 | 40 / 12 / 3 / 5 | 4, 0.080 [0.026, 0.167] | 3, 0.043 [0.012, 0.096] |
| r/Israel (60) | 10 / 13 / 6 / 30 / 1 | 30 / 21 / 7 / 2 | 2, 0.018 [0.001, 0.079] | 6, 0.022 [0.005, 0.084] |
| Israeli news channels (34) | 0 / 0 / 1 / 33 / 0 | 33 / 1 / 0 / 0 | 0, [0, 0.078] | 0, [0, 0.078] |

For comparison, the other three frames under the same rules:

| Stratum (n coded) | Targets (G / O / L / N / A) | Acts (A0 / A1 / A2 / A3) | Eliminationist | Armed struggle against an organization |
|---|---|---|---|---|
| Gaza-side news channel (44) | 0 / 2 / 5 / 37 / 0 | 37 / 7 / 0 / 0 | 0, [0, 0.079] | 0, [0, 0.079] |
| r/Palestine (60) | 11 / 14 / 9 / 24 / 2 | 24 / 36 / 0 / 0 | 0, [0, 0.078] | 0, [0, 0.078] |
| Western replies on X (36) | 2 / 4 / 8 / 19 / 3 | 19 / 15 / 1 / 1 | 1, 0.016 [0.001, 0.079] | 1, 0.048 [0.004, 0.144] |

## What this does to the "12%"

The T3 estimate for right-wing Israeli Telegram (7 of 60 coded, posterior mean 0.12) is a mixture. Of the
seven T3 posts: two are armed struggle against an organization (target O, act A2); one is eliminationist
(target G, act A3); one has an ambiguous target and act A3; three carry no target or act at all (praise of
sacrifice or of soldiers with no object, target N). So T3 is not a rate of anything one can call
eliminationism: at most two of seven, in a sample of 60, meet the derived eliminationist flag or come
near it. The same exercise on T4 in that frame: of four T4 posts, three are G with A3 and one is G with A1.
Posts that delegitimize a whole people in that frame mostly also call for its destruction or expulsion.

## What the sample can and cannot say about the asymmetry premise

The author's premise is that Hamas lacks jus ad bellum and that its stated mission is eliminationist, so
that no support of that mission can be non-eliminationist, and that the Israeli far right argues for more
than the state's aims. The pilot cannot test any of this:

1. **There is no Hamas-authored text in the sample.** The Gaza-side frame is a news channel; r/Palestine is
   a discussion forum. A null count of A3 posts there says nothing about Hamas's own rhetoric. A claim
   that Hamas uses delegitimization and dehumanization needs its own documents as the corpus (the 1988
   Charter and the 2017 document are the obvious primary sources; their wording must be read in full
   before anything is quoted, and has not been read for this note).
2. **The instrument must not contain the premise.** If a code made "support for Hamas" eliminationist by
   definition, every Hamas-supportive text would be eliminationist and no data could say otherwise. The
   premise belongs in the interpretation, labelled as taken as given with its sources, and the codes stay
   the same for every speaker. Symmetric measurement is not a claim of moral or legal equivalence.
3. **Imputing a mission to supporters is the invariant's first element.** An organization's aims are
   documented in its texts. A person who tells a pollster that Hamas is the party they support has not
   thereby endorsed those aims; polls in the paper (identification between 27% and 42% in Gaza) measure
   identification under coercion and preference falsification, and the paper already says they are bounds.
   The organization/population distinction that the codebook draws is what lets the paper say both that
   the organization's aims are eliminationist and that the people living under it are not collectively
   culpable. Collapsing the two would contradict the paper's own classification.
4. **"The Israeli far right argues for more than the state aims to do"** is testable but not by this
   sample. It needs a corpus of official statements (government, IDF) coded with the same axes, to compare
   A3 and G rates against the far-right frame. The sequel design (Netanyahu and Eisenkot) is the natural
   place.

## Limits of this run

Language-model coders; target kappa 0.60; one adjudicator; 34 to 60 posts per frame, so intervals are wide
(an upper limit near 0.08 where nothing was observed); frames differ in platform, period and kind of
outlet as well as side; frames are text sources, not populations of people. The codes were applied to
posts first drawn and coded for T1-T6, so the sampling cells (and the classifier-flagged oversampling of
rare themes) are those of the pilot.

## The explainers (tropes of power and of strong-but-weak)

The author's explainers describe two rhetorical moves, exaggerated power and the pairing of power with
contempt for weakness, as ways of suspending norms. They were not coded here. If wanted, they can be added
as two binary themes in the next round (target depicted as secretly all-powerful; the same target depicted
as contemptibly weak) and applied by one rule to every frame, so that the claim that the pairing licenses
violations of standards and norms becomes a test with a failure condition.
