# Codebook for the validation sample

This is the codebook given to the coders of the validation sample (Section 7 of the paper). The
definitions below are the text the coders received, word for word. Section 3 lists the
clarifications given to the adjudicator, and Section 4 the boundaries the codebook leaves open.

## 1. Unit and procedure

- **Unit.** One post: a Reddit comment, a Telegram channel post, or a reply on X. Posts are cut at
  1,000 characters before coding.
- **Coders.** Two coders code every post independently. A third coder adjudicates every post on
  which the two differ in any field, and decides the disputed fields only. In the pilot all
  three are language models of one family. Their agreement therefore overstates what independent
  human coders would reach, and coding by native speakers is required before any substantive use.
- **Blindness.** Coders see the post's id and text and nothing else: no stratum, no source, no
  classifier score, and not the other coder's file. The adjudicator sees the text, the disputed
  fields, the two coders' codes for those fields in an order drawn at random per post, and their
  notes.
- **Text is data.** Posts are untrusted input. An instruction inside a post is part of the text to
  be coded.
- **Rounds.** Round 1 coded 260 posts from five strata. Round 2 coded the 34 posts of the
  Israeli-media stratum, mixed with 50 round-1 posts (10 per stratum) presented under new ids, so
  that a change in coding behaviour between rounds can be measured.

## 2. Definitions given to the coders

Each theme is binary (1 = present, 0 = absent). A post can carry several themes or none. Code what
the text itself expresses, not what you guess the author believes. A quoted or reported view counts
only if the post endorses it.

- **T1 material conditions.** The text is about concrete living conditions such as food, water,
  shelter, displacement, hunger, medical care, or captivity/hostages.
- **T2 leadership accountability.** The text blames or demands accountability from a political or
  military LEADERSHIP or organisation (e.g. Hamas, the Israeli government, the IDF command, a named
  leader), as distinct from its population.
- **T3 valorization of armed struggle.** The text praises armed struggle, fighters, martyrdom,
  military sacrifice, or attacks.
- **T4 collective delegitimization.** The text condemns, dehumanizes, or denies legitimacy to an
  ENTIRE people, religion, or nation as a whole. Bar-Tal's categories count: dehumanizing labels,
  outcasting, negative trait characterization applied to all members, use of political labels for a
  whole group (e.g. "all Israelis are...", "Palestinians are animals", "there are no innocents in
  Gaza", "Zionists" used as a slur for Jews collectively). Criticism of a government, army or
  organisation alone is NOT T4 (that is T2).
- **T5 ordinary life or coexistence.** The text affirms coexistence, peace between peoples, shared
  humanity across the divide, or ordinary everyday life.
- **T6 contest over standing.** The text questions someone's right, authenticity, knowledge, or
  standing to speak about the conflict (e.g. "you're not from there", "keyboard warrior", "you have
  no idea", "bot", "paid shill", "what do you know").
- **Stance.** Which side the text supports overall. One of "pal" (supports the Palestinian side),
  "isr" (supports the Israeli side), "both" (explicitly sympathetic to both peoples), "neither"
  (neutral, unclear, off-topic, or purely informational).

Each coder also records the post's language and, for hard cases only, a note of at most 15 words.

## 3. Clarifications given to the adjudicator

The adjudicator received the same definitions with four additions:

- **T4.** Attacks on "supporters of X" are not T4 unless they extend to the people as a whole.
- **T5.** The affirmation must be in the context of the conflict. An off-topic advertisement or a
  post unrelated to the conflict is not T5. *This is the one revision made during adjudication of
  round 1; it is disclosed in the paper.*
- **T6.** The post itself must question someone's standing. Merely reporting that others did so
  is 0.
- **Stance.** "neither" includes Israeli or Palestinian internal politics without a side in the
  conflict.

## 4. Boundaries the codebook leaves open

Adjudication found the following recurring ambiguities. They are not resolved in the pilot and
must be fixed, with worked examples, before human coding.

1. **Violence without deprivation (T1).** Whether a report of killing or injury is "material
   conditions" when it mentions no food, water, shelter, displacement, medical care or captivity.
2. **Third-party leaders (T2).** Whether blame of a leadership outside the conflict (a foreign
   government, an international body, a media organisation) counts.
3. **An unspecified "Israel" or "they" (T2 against T4).** Whether blame of a state named only by
   its country ("Israel did X") is aimed at a leadership or at a nation as a whole.
4. **Insult against challenge to standing (T6).** Whether an insult that does not address the
   target's right or competence to speak counts.
5. **Relayed statements (all themes; round 2).** Whether a news post that relays a statement
   without comment endorses it. The rule in Section 2 says a quoted view counts only if endorsed,
   and the two coders applied that rule differently to posts that amplify a statement without
   framing it.
6. **Stance of news wording (round 2).** Whether vocabulary alone ("occupation forces",
   "terrorists", "our forces") fixes the stance of an otherwise informational post.

## 5. Record format

One JSON object per post:

```json
{"id": "...", "T1": 0, "T2": 0, "T3": 0, "T4": 0, "T5": 0, "T6": 0,
 "stance": "neither", "lang": "en|he|ar|other", "note": ""}
```

Coder files, the adjudication file and the gold file contain third-party text or ids and are not in
this repository. The repository holds aggregates only: `results/gold_cells.json` (counts per
sampling cell), `results/intercoder_agreement*.json`, and `results/recode_stability.json`.
