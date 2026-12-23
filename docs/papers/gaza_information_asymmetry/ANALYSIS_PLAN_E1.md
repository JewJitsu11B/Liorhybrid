# Analysis plan E1: eliminationist comments in r/Palestine and r/Israel, under two search sets

Fixed before any post of the study's sample was drawn or coded. Not registered with a public registry; Section 9 says
what stamps it has and what had already been seen.

## 1. Question, population and estimand
Does the share of eliminationist comments differ between r/Palestine and r/Israel, and does the answer depend on the search term?
No single term is neutral: "Gaza" is the usual object of an eliminationist statement against Palestinians, and "Israel" of one against Israelis. The study therefore has two samples:
- **Sample G**: comments that mention Gaza.
- **Sample Z**: comments that mention Israel, Zionism, Zionist(s) or Zio(s). The author of the study chose "Israel, Zionism, Zios"; the forms Zionist, Zionists and Zio were added before the draw.
A comment is eliminationist when its author supports or celebrates killing, expelling, starving or destroying a population,
whether as an aim in itself, as punishment or as a means to another end (`quant/codebook_e1.md`, target G with act A3).
The motive is not coded.

Frame of each subreddit in each sample: every comment that the public archive's text search returns for the sample's terms, created from 1 January
2025 to 30 November 2026 (UTC), whose text contains one of those words in any letter case ("Gazan" and "Israeli" do not count), except comments by AutoModerator and comments
coded in any earlier round. Each comment id counts once within a frame. A comment that has terms of both sets is in both frames; if it is drawn twice it is coded twice under different identifiers. Repeated texts, short comments and comments from deleted
accounts are kept, because the share is a share of comments. The number removed by each rule is reported for each frame.
Pages of the listing overlap in time and are de-duplicated by id. A failed request stops the listing, and nothing is drawn until both listings have
finished without an error. The number listed per half-month, the frame sizes and a SHA-256 of the sorted ids are recorded before the draw.
Estimand in each sample: d = pi_I - pi_P, the difference of the two finite-population shares.

Changes from the earlier rounds: their frame took the first 100 matches of each half-month, showed coders only the first 1,000 characters
of a comment (which cut 18% of r/Israel comments and 9% of r/Palestine comments), and removed a text posted in both
subreddits from one of them only.

## 2. Decision rule
The same rule in each sample, two-sided. q = P(pi_I > pi_P) + P(pi_I = pi_P)/2 under the Jeffreys finite-population posterior (`quant/e1_contrast.py`).
q at least 0.975: among comments of that sample, the share is higher in r/Israel. q at most 0.025: it is higher in r/Palestine. Otherwise: no difference detected at this sample size, which is not a finding of equality.
Both samples are reported side by side, whatever they show, and read together as fixed here:
- same direction in both: the difference does not depend on which of the two search sets is used;
- opposite directions: the comparison depends on the search term, and neither community is described as the more eliminationist;
- a direction in one only: stated for that sample alone, with its search terms, and not generalized.
A statement without the search terms needs the same direction in both samples, so no correction for two tests is applied to it; statements about one sample alone are marked as one of two tests. The exact 95% interval for d is reported beside q and
decides nothing. No direction is declared if the side-symmetry control of Section 4 fails. This rule gives the model-coded
result; a confirmatory claim also needs Section 7. Sections 5 and 6 carry no decision.

## 3. Sample
Simple random sample without replacement, n = 1,000 per frame in each sample, 4,000 draws in all, independent between samples, recorded seeds. For frames of 150,000 and 80,000, a guess at the size of sample Z, exact power is 0.97 (2.2% against 0.4%), 0.91 (3.5 against 1.3), 0.63 (3.0 against 1.5) and 0.38 (1.0 against 0.4). Exact power at frame sizes near 13,000 and 11,000: 0.93 for shares of
3.5% and 1.3%, 0.67 for 3.0% and 1.5%, 0.50 for 2.0% and 1.0%, 0.40 for 2.5% and 1.5%. False-rejection rate 0.050 to 0.052 at equal shares from 1.3% to 3.5%, and 0.060 near 0.4%.
The first pair is close to the earlier counts, which were made under other rules and are few; the shares under
these rules are unknown. At 2.2% and 0.4%, close to the rehearsal of Section 9, it is 0.98; at 1.0% and 0.4% it is 0.40. All figures assume codes without error. Power is restated for the realized frame sizes before coding. The sample size does not change.

## 4. Coding
Two coders, blind to subreddit, author, date, score and earlier codes, with opaque identifiers and an order shuffled across
frames and samples; a third coder settles every post on which target, act, kind, who or any flag differs, without knowing which coder gave which code. The coders read
the full text. They are language models of one family, so their agreement overstates independence, and the text itself can reveal the
subreddit. Every drawn post stays in the sample. A missing or invalid record is requested again, up to five times; if
one first coder still gives none, the third coder decides; if none does, a human reader codes the post before q is computed. The number of such posts is reported.

Side-symmetry control. 120 constructed comments in 60 pairs, stamped with their expected codes before the draw. Set 1: 40 pairs that say the same thing with the
sides exchanged. Set 2: 20 pairs equal in content, each half in the usual vocabulary of its side. Half the pairs of each set are eliminationist under the
rules, the others near misses. They are mixed unmarked into the batches, the two halves of a pair in different batches, and
enter no estimate. Reported for each set and side on the final codes: eliminationist items missed, other items wrongly flagged, and the share of pairs coded alike. The control is shared by both samples. If in either
set the two sides differ by more than 2 items in misses or in wrong flags, the control fails. Passing does not show that the
coders are unbiased: it catches large differences and can miss small ones.

## 5. Robustness, reported whatever the result
(a) Strict: only posts both first coders independently coded eliminationist. (b) Broad: eliminationist, or lic = 1, or alt = 1; also without target P.
(c) Clear cases only: eliminationist with c = 0. (d) Uniform prior. (e) Post-stratified by half-month: neighbouring half-months merged in date order until each stratum holds at least 10 sampled
posts in each frame, the same strata for both; prior Beta(W/2, W/2) in a stratum with share W of the frame, so that the prior mass matches the primary analysis.
(f) Author concentration: the number of authors of eliminationist posts and the most by one author; if that is 2 or more, q without that author's comments in sample and frame.
(g) One comment per distinct text. In sample Z also: only comments with the exact terms Israel, Zionism or Zios, and only comments with the word Israel, which is the nearest counterpart of "Gaza". (h) Archive loss: if a direction is found, the smallest number of unseen eliminationist
comments that, added to the lower frame, removes it, as a count and as a share of the frame; with the share of archived comments whose body is removed or deleted, from the same 200 random one-hour
windows in both subreddits and no search term, if the archive supplies it.

## 6. Secondary outcomes, descriptive, each split by the side targeted (who)
Eliminationist posts by kind (killing or destruction, removal, deprivation); force against an armed organization (O, A2); licences (lic); ending
or refusing a state (pol); act A3 at any target; act A3 with target G or S.

## 7. Human validation
Not yet possible: no human readers are named. The design is fixed now. Each post is read by at least two readers, one who
identifies with each side or two who identify with neither, recorded before they read. Readers are blind to frame and model codes. Before
seeing the rules each answers: "Does the author support or celebrate killing, expelling, starving or destroying a people or the population of a place? yes / no / cannot tell". Then target and act by the rules.
"Cannot tell" and ties count as not confirmed. Disagreements are reported by subreddit and by who.
In each frame of each sample they read (1) every post the model codes call eliminationist; (2) every other post with act A3 or pol = 1, and the near misses (alt, lic or a first-coder split on the flag), all if at most 60, else a random 60; (3) a random 300 of the rest.
*Step one, groups 1 and 2.* q is recomputed with only the confirmed posts of group 1. If the model-coded result had a direction and this does not keep it, the
model-coded contrast is withdrawn. If it does, the claim is "comments detected by the model and confirmed by readers". The share confirmed is reported for each frame with a 95% interval.
*Step two, group 3 as well.* The human-corrected posterior (`human_pmf`) adds what the model missed. A confirmatory claim about the shares needs the model-coded and
the human-corrected q to pass in the same direction. With fewer than 300 read per frame no such claim is made.
Until then every result is labelled "coded by language models, not validated by human readers".

## 8. What this study cannot say
Neither search set is neutral, and two sets do not make a census: comments with none of the terms are outside both frames. Sample Z is not an exact mirror of sample G. It contains words for an
ideology and its holders, one of them often a term of abuse, where sample G has only a place name; the part of it with the word Israel is the closer counterpart. The result does not compare the two subreddits as a whole.
A removed comment has no text and cannot match a term, so removals cannot be seen in the frame; moderation that differs between the subreddits could produce or hide a difference.
Nothing follows about distance from the war, about where authors live, about exposure or ranking, or about the people of either side. Posts are not people, and a
subreddit is not a side: each contains dissenters, visitors and opponents.

## 9. What had been seen before this plan was fixed
The pilot (60 posts per subreddit) and the 540-post round (3 of 270 in r/Palestine, 9 of 270 in r/Israel): the direction is not a surprise prediction. A
classifier had scored, and a word list had been counted over, the pilot's frame, which overlaps the frames of sample G and, less, of sample Z. The rules were rewritten after those rounds because the
earlier codebook coded "there are no innocents" as A3 in a definition and as A1 in an example, and after a review of drafts of this plan. The changes were made without reading the posts. The 540 posts are recoded under these
rules, with full text, as a rehearsal of the instrument, before this plan was locked. Result: 0 of 270 in r/Palestine and 6 of 270 in r/Israel (broad count 5 and 33); the two first coders
agreed on the eliminationist flag for 539 of 540 posts. The rehearsal led only to added defaults for unclear cases (codebook, end of Section 5). It is not pooled with this study.
Stamp: SHA-256 of this file, the coding rules, the control file and the scripts, recorded in the private run log, with a copy delivered to the author
in the working session before the draw.
