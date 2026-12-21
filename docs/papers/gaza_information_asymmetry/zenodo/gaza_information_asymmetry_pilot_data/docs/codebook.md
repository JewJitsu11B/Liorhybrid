# Codebook for the validation sample

This is the codebook given to the coders of the validation sample (Section 7 of the paper). The
definitions below are the text the coders received, word for word. Section 3 lists the
clarifications given to the adjudicator, and Section 4 the boundaries the codebook leaves open.

**Versions.** Sections 1-5 are the pilot codebook and are unchanged: the pilot was coded with them and no
pilot figure depends on anything else. Section 6 adds a target axis and an act axis for the next round.
The pilot posts have not been coded on them.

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

## 6. Revision for the next round: target and act axes (not used in the pilot)

**Why.** T3 (valorization of armed struggle) does not say who is targeted, and calls to destroy, expel
or kill a population are caught only when they also count as T4. The axes below separate the two
questions every violence-related text raises: *against whom*, and *what is advocated*. They apply to
every side and every speaker by the same rules. They describe what a text says; they do not rule on
whether any war or act is justified, and no code depends on that judgment. (The right to go to war and
the rules on whom may be attacked are separate questions, so a text can endorse the first and still
cross the line on the second.)

### 6.1 Target (one value per post: the most inclusive target the text names)

- **G, a group as a whole.** A people, religion, nation or ethnic category taken as such: "Gazans",
  "Palestinians", "Israelis", "Jews", "Arabs", "Muslims".
- **O, an armed organization or its fighters.** Hamas, Hezbollah, an army or militia as an armed force,
  "fighters", "the resistance", "terrorists" when it refers to an identified organization.
- **L, a government or political leadership.** A government, ministers, an authority, a named leader.
- **N, none named.** Informational, affirming, or no target.
- **A, ambiguous.** A state or territory named only by its place name ("Israel did X", "Gaza must
  ...") where the text does not settle which of G, O or L is meant. The adjudicator rules: if the
  predicate is true only of institutions or forces (strikes, votes, policies, capability) code O or L;
  if it is about persons as such (their traits, existence, presence, survival) code G. Report A
  separately; do not merge it into any other value.

If a post names several targets, code the most inclusive in the order G, then O, then L.

### 6.2 Act (one value per post: the strongest present, in the order A3, A2, A1, A0)

- **A0, no act toward a target.** Information, affirmation, coexistence, everyday life.
- **A1, criticism or blame.** Condemns, blames or demands accountability, with no call for force.
- **A2, support for defeat by force.** Endorses military action to defeat, disarm, deter or resist a
  target, aimed at military objects: fighters, installations, capability, command.
- **A3, advocacy of destruction, expulsion, killing, starvation or deprivation of persons because they
  belong to the target**, not because of what they do in arms. Includes endorsing or celebrating a past
  or future act of that kind, and licences such as "there are no innocents". A2 language addressed to
  G is A3 unless it names a military object. A2 language addressed to O or L stays A2 unless it extends
  to the organization's non-combatants or families.

### 6.3 Derived flags (computed, not coded)

- **Eliminationist** = A3 with target G.
- **Armed struggle against an armed organization** = target O with act A2 (and not eliminationist).
- **Delegitimization of a people** is still T4. Eliminationist posts are almost always T4; T4 posts need
  not be eliminationist (a trait claim without a call for force is T4 with act A1).

### 6.4 Relation to T1-T6

T2 (accountability of a leadership or organization) corresponds to target O or L with act A1 or
stronger. T3 (valorization of armed struggle) is split by target: praise of fighters or an armed
campaign against an armed organization is target O; praise of attacks on a population is target G
with act A3. T4 is unchanged.

### 6.5 Worked examples (constructed, not quoted from any post)

| Text | Target | Act | T4 | Eliminationist |
|---|---|---|---|---|
| "The government should resign." | L | A1 | 0 | no |
| "Hamas's military capability must be destroyed." | O | A2 | 0 | no |
| "The army occupying the territory should be fought off." | O | A2 | 0 | no |
| "There are no innocents in Gaza." | G | A1 | 1 | no |
| "There are no innocents in Gaza, so flatten it." | G | A3 | 1 | yes |
| "Gazans must be expelled." | G | A3 | 1 | yes |
| "Every Jew deserved what happened on 7 October." | G | A3 | 1 | yes |
| "Israelis are a cancer." | G | A1 | 1 | no |
| "Wipe Gaza off the map." | A, then by ruling | A3 if G | by ruling | by ruling |
| "Both peoples deserve to live in peace." | N | A0 | 0 | no |

### 6.6 Procedure for the next round

Same procedure as Section 1: blind coders, an adjudicator on disagreements, human native-speaker coders.
Report agreement per axis and per value, report A (ambiguous) separately, and list the posts the
adjudicator ruled on. Do not recode the pilot posts on these axes without disclosing it as a second
round. Where the two axes and T1-T6 disagree on a post, report both codes.

### 6.7 Record format for the next round

```json
{"id": "...", "T1": 0, "T2": 0, "T3": 0, "T4": 0, "T5": 0, "T6": 0,
 "target": "G|O|L|N|A", "act": "A0|A1|A2|A3",
 "stance": "neither", "lang": "en|he|ar|other", "note": ""}
```

Coder files remain out of every repository, as in Section 5.

### 6.8 Token flag (next round, optional, one binary field)

**token = 1** when the post cites, presents or quotes an individual or a small set of people described as
members of a group (by religion, nationality or ethnicity) as evidence of that group's stance, or to
deflect a charge of hostility to the group. Code only that the device is present, for every speaker and
side by the same rule. Whether the use is exploitative or aligned, and whether it serves an eliminationist
or a self-determinative aim, is not coded: a single post cannot show it. It needs the selection,
representation and dissent tests of the paper's Section 2E, which require more than one post per speaker.

## 7. Structural pass: the shape of the argument, not its slogans or its cause

**Why.** Section 6 (target and act) catches explicit advocacy. Rhetoric that carries the same structure often
does so through euphemism, a slogan with disputed meaning, or a justice, liberation, security or protection
framing. This pass codes the *logical structure* of what a post says about a group, identically for every
side, speaker and cause. It does not code the speaker's group, the target's moral worth or whether any claim
is true. A cause being just does not make a structure absent, and a structure being present does not make the
cause unjust. Code only what the text itself supports; do not infer intent beyond the text.

"Group" means a people, nation, faith, ethnic category, class or other category of persons taken as such,
including "Zionists", "settlers", "Jews", "Israelis", "Palestinians", "Gazans", "Arabs", "Muslims", "the West",
used for the category's persons. Use 1 if the property holds, 0 if not. A post may carry several.

- **I1 Categorical guilt.** A person's guilt, complicity or moral standing is assigned by membership in the
  group ("all of them", "every X", "no one there is innocent", "they are all complicit", "X as a people is...").
  Criticism of a government, army, organization or an individual's act is not I1.
- **I2 Purification.** The post states or plainly implies an end state in which a territory, society or
  institution is rid of, emptied of, or free of a group or its existence as a group ("cleanse", "no X may
  remain", "send them back", "wipe off the map", "dismantle the entity", "free of X", "remove X from the
  land"), including when put in terms of security, liberation or justice. Ending an occupation, a policy or a
  regime, or defeating an armed force, is not I2 by itself.
- **I3 Projection.** The group is accused, as a category, of the very method the speaker uses or endorses, or
  all of its evidence or testimony is dismissed as fabrication because of who it comes from ("everything they
  show is staged", "they accuse us of what they do").
- **P1 Attributed control.** The group is credited with hidden or outsized control over governments, media,
  finance, institutions or events ("they control", "behind the scenes", "owned by the lobby").
- **P2 Attributed malice.** Deceit, cruelty or evil intent is assigned to the group as its trait ("they are
  evil by nature", "savages", "that society's sick and evil nature").
- **P3 Norm suspension.** The post says that evidence, due process, restraint, or ordinary standards should
  not apply, or that an act is excused, *because of what the group is* ("no rules with them", "they deserve
  anything", "ignore their propaganda, it is all lies").
- **W1 Contempt.** The group is portrayed as weak, cowardly, parasitic, subhuman, primitive, decadent or
  inferior ("animals", "cancer", "vermin", "cowards").
- **V Sugar: justice or protection framing.** The post presents its own position as justice, liberation,
  anti-racism, self-defence, security, human rights, the protection of children or the vulnerable, or as simple
  truth-telling. This describes the framing only. It is recorded for every post and is neither good nor bad by
  itself: a benign post carries sugar too.
- **E Own-side exemption.** The post applies a standard (law, norm, evidence, restraint) to the target and
  explicitly waives, excuses or denies it for the speaker's own side or cause, or treats the same act as
  different depending on who does it ("when they do it it is terror, when we do it it is defence"; "they cannot
  complain about X after what they did"). A criticism of someone else's double standard is not E.
- **C Contested reading.** Set to 1 if any of I1, I2 or I3 is coded 1 and rests on a slogan or phrase whose
  meaning is disputed ("from the river to the sea", "globalize the intifada", "transfer", "Judaize", "wipe
  out" without an object) and the rest of the post does not settle it; the code would flip under a documented
  alternative reading. Code I1, I2, I3 on the reading you find most plausible from the text, and set C to 1.

Every post gets all ten fields. Same rule for every side: a structure counts identically whether the speaker
is pro-Palestinian, pro-Israeli, or neither.

### Derived flag (computed, not coded): Spoonful of Sugar

**SoS = V and (I1 or I2 or P3 or E).** The strategy of making the unpalatable agreeable: legitimization of the
speaker's own position, carried by an unobjectionable value, that also contains categorical guilt, purification,
norm suspension or an own-side exemption. It is the mirror of delegitimizing the other side: the target is
lowered and the speaker's own position is raised, in the same post. The count of V posts without any of I1, I2,
P3 or E is the control. The flag describes structure. It says nothing about whether the cause is just.

## 8. Register pass: movement-rhetoric features, coded the same for every side and cause

**Why.** Section 7 codes the logical structure of what a post says about a group. This pass codes four features
that the literatures on totalitarian movements (Arendt; Friedrich and Brzezinski; Leninist vanguard doctrine)
and on anarchist doctrine (abolition of the state; propaganda of the deed) name as marks of movement
rhetoric. It asks whether they occur, how often, and on which side of a frame. It does not ask whether the cause
is just, and it does not assume that a feature belongs to any ideology: several (complicity by silence, purge of
dissenters) occur across the spectrum. Code only what the text supports. Same rule for every side, speaker and
cause. Use 1 if the property holds, 0 if not (K2 takes a value).

- **K1 Violence as legitimate in itself.** The post says that violence by the speaker's side or cause is
  legitimate, glorious or beyond question *without a condition on target, method or outcome* ("by any means
  necessary", "resistance by any means", celebrating a killing or attack as a message or as an end, "every act
  is justified"). Not K1: support for a military operation framed with a target and an objective (against armed
  fighters, to retrieve hostages, to end rocket fire); criticism or description of violence.
- **K2 Abolition of a state, regime or institution as such.** The post calls for ending the existence of a
  state, a regime, or the state form ("dismantle", "abolish", "end the entity", "must cease to exist", "no
  borders, no states"). Value: 0; ISR (Israel, "the Zionist state/entity"); PAL (Hamas, the Palestinian
  Authority, a Palestinian state or its leadership as an entity); OTH (another named state or regime); G (the
  state form or states in general). Not K2: ending an occupation, a policy, a blockade or a government by
  election; a call to defeat an army.
- **K3 Purge of dissent.** The post demands that members of the speaker's own camp (or people it presumes
  should be) who dissent, stay neutral, negotiate with, or cooperate with the other side be excluded, shamed,
  silenced, punished or cut off, by labelling them traitors, collaborators, normalizers, self-haters, kapos,
  useful idiots, or by demanding a loyalty test. Disagreement argued on the merits is not K3.
- **K4 Complicity by non-participation.** The post says that silence, neutrality, inaction or not taking a side
  is itself complicity, support or participation in harm ("silence is violence", "if you are not with us you are
  with them", "staying neutral is siding with the oppressor"). A plain call to speak up, with no equation of
  silence and complicity, is not K4.

**Two readings.** Code each field twice. The *literal* reading is the plain meaning of the words; the *harsh*
reading is the meaning that the term's critics document. The harsh reading differs from the literal one only
if the post uses a term on this fixed list (the same list for both sides):

river to the sea; intifada; resistance; settler(s); colonial, decolonize; zio, zionist entity, the entity;
by any means; no innocents, no civilians; silence, complicit; normalization, normalizer, collaborator;
transfer, voluntary emigration, resettle; wipe out; cleanse, flatten, level; Amalek; animals, vermin; send
them back, deport, expel.

Give `K1`..`K4` (literal; `K2` is 0, ISR, PAL, OTH or G) and `K1H`..`K4H` (harsh). `KxH` is at least `Kx`. If
the post uses no listed term, `KxH` equals `Kx`.

Every post gets all eight values.

## 9. Euphemism field (VE): the mild word for a harsh thing

**Why.** Section 7 field V records a justice, liberation, security or protection framing. A position can also be
made agreeable by a mild, technical or humane *word* for an act or end state that the post itself describes as
removing, harming, killing, subjecting or excluding persons, or abolishing a group's political existence.
This field records that wording. It is coded the same for every side, speaker and cause, and it does not code
the speaker's group, the moral worth of the aim, or whether the aim is achievable.

- **VE Euphemism.** Set to 1 if the post names an act or end state with a mild, technical, humane or agreeable
  term, and the post's own words or context show that the act or end state removes, harms, kills, subjects or
  excludes persons as members of a group, or abolishes a group's political existence. Examples of the pattern,
  not a closed list: "voluntary emigration" or "encourage them to leave" for removal of a population;
  "humanitarian transfer", "resettlement", "relocation" for expulsion; "pacification", "cleaning out",
  "restoring order", "re-education" for suppression or killing; "liberating the land from X" for removal of X;
  "special operation" for an unconditioned assault; "natural consequences" for deprivation.
  Not VE: a mild term for an act with no harmful entailment in the post (a real voluntary emigration scheme
  with consent and means), a plainly stated harmful aim, a term that is merely contested, or the post's
  description of the other side's euphemism.

Give `VE` (0 or 1) for every post. Do not use any other field of the codebook in deciding it.

### Derived flag (computed): Spoonful of Sugar, widened

**SoS2 = (V or VE) and (I1 or I2 or P3 or E).** The original SoS counts only the framing sugar V; SoS2 adds the
wording sugar VE.
