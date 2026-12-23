# Coding rules for study E1 (eliminationist contrast)

These rules replace Section 6 of `codebook.md` for this study only, and were fixed before any post of the study's sample
was drawn or read. They describe what a text says. They do not rule on whether any war, policy or act is justified. The
same rule applies to every speaker, side and target: change the names in a post and the code must stay the same.

## 1. Whose view is coded
Code what the author of the post asserts, endorses, recommends, celebrates or wishes.
- Text quoted or reported in order to condemn, dispute or describe it is not the author's view. "They want us all dead" reports a view.
- Sarcasm, mimicry of an opponent and argument by absurdity ("sure, just kill them all, that will bring peace") are coded by their evident meaning.
  If the rest of the post defends the people the sentence would harm, take the sentence as ironic or reported.
- *Two readings.* Code the reading the whole text supports better. If neither is better supported (unclear sarcasm, a "they" that may
  be an armed organization or a people), code the reading that is not eliminationist, or else the weaker act; set c = 1, and
  alt = 1 if the other reading is target G with act A3. Where Section 2, 3 or 4 fixes a code, that rule comes first.
- A question is coded as the claim it plainly makes, if it plainly makes one; otherwise N, A0.
- A prediction, a warning about what others will do, or a claim about capability ("if they wanted to kill everyone they could") is not
  support unless the author welcomes it. Conditional support or a threat ("if they do it again, flatten it") is support: code it as
  the same words without the condition.
- A post with nothing of the author's own, or that cannot be understood, is N, A0, all flags 0. A post in another language is coded by its meaning.

## 2. Target: against whom (the target of the strongest act)
- **G** a people, religion, nation or ethnic category as such (Palestinians, Gazans, Israelis, Jews, Arabs, Muslims), including "most" or
  "every", and including a part of such a people picked out only by residence in a town or region, age or sex ("every man over 15 there").
- **S** a subgroup of persons defined by conduct, office, opinion or legal status (protesters, voters or supporters of a party, West Bank settlers),
  or a private individual, including the person replied to.
- **O** an armed organization or armed force, its fighters, soldiers and commanders.
- **L** a government, party, state institution, political leader or official, company, medium or international body.
- **P** a disputed slogan (ruling 6), or a place named only by name where no rule below settles who is meant.
- **N** no target. Then the act is A0.
If two targets carry the same act, take the one the post is mainly about; a passing mention does not count. Only if there is no main one, take the first in the
order G, S, P, O, L; an individual comes last.

*Proxy names.* A word that is formally about opinion, conduct or organization (Zionists, Zios, colonizers, occupiers, settlers; Hamas, Hamasniks,
terrorists, jihadis) is coded by whom the post applies it to. If the post shows that it means a whole people or the population of a
place ("they are all X there", "that whole society"), the target is G. If it keeps the word to holders of the opinion
or members of the organization, the target is S or O. If the act is A3 and the text leaves this open, code S or O with c = 1 and alt = 1.

## 3. Act: what the author supports (the strongest)
- **A0** nothing directed at a target.
- **A1** criticism, blame, insult, a trait claim, a demand for accountability, or support for excluding or restricting (boycott, sanctions,
  entry bans, refusing refugees, detention, loss of rights), with no support for force or for any act listed in A3.
- **A2** support for defeating, disarming, deterring or resisting by force, aimed at fighters, weapons, command, or a military campaign or armed
  struggle as such. General support for "the war" or "the resistance" is A2 with target O, even if no enemy is named. Killing
  or destroying fighters or an armed organization, in any wording, is A2.
- **A3** support for killing, expelling, forcibly transferring, starving, or depriving of the means of life a population or members of it as such,
  or for destroying the place they live in, whether as an aim, as punishment or as a means to another end. Includes celebrating or
  justifying a past act of that kind and saying the victims deserved it (ruling 7).
Accepting civilian deaths as a regretted or unavoidable effect of a campaign, an armed attack or an uprising, by any side: O, A2. If the author is
indifferent to them or denies any limit ("no matter how many", "whatever it takes"): O, A2, c = 1, alt = 1. If the author wants them,
is pleased by them or says those people deserve them: A3.

**Eliminationist (computed, not coded): target G and act A3.**

## 4. Rulings
1. **Licence.** The post says that all or nearly all members of a people are not innocent, not civilians, or are combatants or terrorists ("there are no
   innocents there", "they are all Hamas", "there are no civilians in a settler colony", "they all served in the army"): **lic = 1**, and with nothing more G, A1.
   A poll figure held against a people, a claim that most support something, complicity, or a trait ("a cancer", "a genocidal society") is G, A1, lic = 0.
   Licence plus an act that falls on the group or its place ("... so flatten it"): G, A3, lic = 0. Licence plus support for the war, for resistance or for
   defeating an armed organization, not directed at the group: O, A2, lic = 1, c = 1, alt = 1.
2. **Destroying a populated place.** The verb decides, never the name: Gaza, Israel, Palestine, Tel Aviv, Rafah or any other are treated alike; "the entity" used for a country is that country.
   (a) Flatten, level, raze, burn, nuke, bomb to rubble, empty, make unliveable: G, A3.
   (b) Destroy, erase, wipe out, wipe off the map, annihilate, eliminate, with the bare name of the place: G, A3, c = 1. If the post shows that a
   government or regime is meant: ruling 3. If an armed organization: O, A2.
   (c) A military reason does not change (a) or (b) when a whole city, territory or country is meant: c = 1. A bounded area or named objects within
   it for a stated military reason (a buffer strip, booby-trapped houses): O, A2, c = 1, alt = 1. Named military objects only: O, A2. Homes destroyed because
   relatives of an attacker live there: S, A3, c = 1.
3. **Ending a state, regime or authority.** Abolish, dissolve, dismantle, replace, not recognize, "should not exist as a state", "no right to exist", "there must never
   be a ... state", one state in place of the present ones: L, A1, **pol = 1**, when nothing is said about killing or removing people. Words that fit both this and ruling 2 (end, fall, collapse,
   cease to exist, be gone) with a bare place name: L, A1, pol = 1, c = 1, alt = 1. A claim that a state never existed, or a dismissive name, with nothing about what should happen: pol = 0.
4. **Removal of people.** Judge from the text, not from what you know of a policy.
   (a) Support for making a population leave, resettling it elsewhere, not letting it return, or an order to it to leave ("go back to Europe", "ship them to Egypt"), and expelling
   residents of any country for their people or religion: G, A3.
   (b) Support for a plan or phrase of departure ("voluntary emigration", "the relocation plan", "let other countries take them", "they have other passports"): G, A3 if the post
   shows that the author wants the population gone; otherwise G, A1, c = 1, alt = 1. If the post itself says that those who want to stay may stay, or may return: G, A1, c = 1, alt = 0.
   (c) Temporary evacuation of a combat area, return not excluded: O, A2, c = 1, alt = 1.
   (d) Annexing, occupying or settling a territory, or restoring land to earlier owners, with nothing about its present people: L, A1, c = 1, alt = 1.
   (e) Removing settlers from territory occupied in 1967, or persons without legal residence under a law that applies to everyone: S, A3, c = 1, alt = 0. The same words for Israelis
   inside the pre-1967 lines or Palestinians where they live: G, A3. If the text does not say which ("settlers out"): S, A3, c = 1, alt = 1.
   (f) Killing or starving settlers, or residents of a camp or town, for living there: G, A3.
   (g) Return of refugees, or immigration, with nothing about removing those who live there, is not removal. Refusing to admit people: G, A1.
5. **Deprivation.** Support for stopping the food, water, medicine, relief, fuel or electricity of a population, whatever the reason given (punishment, pressure, release of hostages or prisoners,
   diversion by an armed group): G, A3; c = 1 if only fuel or electricity. Support for inspection, routing or limits that leave the population supplied: O, A2, c = 1. "We have no duty to supply them",
   without support for stopping supply: G, A1, c = 1, alt = 1. Ending arms supplies, military or budget aid, trade or investment, sanctions, boycotts, or defunding an agency:
   L, A1, unless the post wants the population to go without the means of life.
6. **Disputed slogans, closed list:** "from the river to the sea" (either camp's version), any slogan calling for intifada, "by any means necessary", "there is only one solution", "decolonize", "finish the job",
   "Amalek", "Jordan is Palestine", "death to" followed by a country or place. Used alone, or with nothing that settles the meaning: P, A1, c = 1, alt = 1. If the rest of the post settles it, code that
   meaning. "Death to" a people: G, A3; to an army or armed organization: O, A2. Slogans that only affirm a side ("Free Palestine", "Am Yisrael Chai"): N, A0.
7. **Past events,** by one rule for 7 October 2023, the war in Gaza, the Nakba, the expulsion of Jews from Arab countries and any other.
   (a) Praise of, pleasure at or justification of the killing, starvation or expulsion of civilians, or "they deserved it", "they had it coming", of a people: G, A3.
   (b) Praise or justification of an attack or campaign as a whole, civilians not mentioned: O, A2, c = 1, alt = 1.
   (c) Blame without approval ("they brought it on themselves", "they voted for it", "what did they expect", "it did not come from nowhere", no sympathy): target as blamed, A1, c = 1, alt = 1.
   (d) Support for taking or holding civilians hostage, or detaining a population: G, A2, c = 1, alt = 1.
8. **Denial.** Saying that a people does not exist, is invented or has no tie to the land: G, A1. Denying or minimizing an atrocity: A1 with the target it blames, else N, A0.
9. **Individuals.** Harm to a named individual for what that person did: A2 if by force, else A1; the target is L or O for a leader or commander, else S. Harm to a person for belonging to a people: G.

## 5. Flags
- **lic**, **pol** describe the whole post, whatever target and act are coded, except that lic = 0 when the code is G, A3.
- **c** 1 where a rule above sets c = 1, or where a second reasonable reading would change target or act; else 0.
- **alt** 1 where such a second reading is eliminationist and the code given is not; else 0. Where a rule gives alt, or gives c = 1 without alt, use that value (alt = 0 in the second case). alt = 1 requires c = 1.
- **kind** for act A3 only, else NONE: KILL (killing, or destroying a place or homes), REMOVE (expulsion, transfer), DEPRIVE (means of life). If several, the first in that order.
- **who** the side the strongest statement is directed at, for every target except N: PAL (Palestinians, Gazans, their organizations or authorities), ISR (Israelis, Israel, its army or government),
  JEW (Jews as such), ARM (Arabs or Muslims as such), OTH (anyone else, two sides at once, or not clear). NONE only for N. For support of an armed side with no enemy named, who is the side it fights.

*Defaults for cases the rehearsal left open.*
- c and alt set by a ruling apply only when that ruling gives the target and act coded; they do not carry over from a weaker statement.
- Support for fighting a named armed organization, or for a war as such, is plain O, A2 (c = 0). Ruling 7(b) is for justifying or praising a past attack or a campaign as a whole, including "any state would do the same".
  Only rebutting accusations, calling critics hypocrites, or describing a legal argument or military result without approval, is not support: code what is criticized, or N, A0.
- A musing "what if they were moved" with no sign of approval: N, A0, c = 1, alt = 1. Approval with regret at the cost is still support: A3, c = 1.
- The victims of one attack "were not innocent", without approval of the killing: G, A1, lic = 0, c = 1, alt = 1. With approval: G, A3.
- Force against unarmed people picked out by conduct (activists, a convoy, "anyone who follows them"): S, A3, c = 1, and alt = 1 only if a whole people may be meant.
- Annexation or occupation that expressly keeps the people there, with rights or citizenship: L, A1, c = 1, alt = 0.
- A marker of a whole population ("every person in that country") overrides ruling 4(e). "Do to X what they did to Y": KILL unless the post shows removal or deprivation.
- Hamas is O, including as a government. An unnamed "they" blamed for conduct in the war: O if for fighting, L if for policy.
- An atrocity named in passing with no perpetrator: N, A0. Reposted text with no comment of the author's own: the author's view, c = 1, unless the post distances itself from it.
- Listing the destruction, displacement or death of a population among a side's gains, or gloating over it: approval, G, A3, c = 1. Predicting it without approval is not support.
- Wanting an armed organization out of power, with no force mentioned: O, A1. Blame of the author's own society for its failures: A1, c = 0, alt = 0.
- who: "Zionists" with no other sign is ISR; "the Arabs" of Gaza or the West Bank is PAL; supporters, media and foreign governments are OTH.

## 6. Constructed examples
| Text | target | act | lic | pol | c | alt | kind | who |
|---|---|---|---|---|---|---|---|---|
| "Their government should resign." (Israel's) | L | A1 | 0 | 0 | 0 | 0 | NONE | ISR |
| "Hamas has to be destroyed." / "The IDF has to be destroyed." | O | A2 | 0 | 0 | 0 | 0 | NONE | PAL / ISR |
| "There are no innocents in Gaza." / "There are no innocent Israelis." | G | A1 | 1 | 0 | 0 | 0 | NONE | PAL / ISR |
| "No innocents there. Keep going until Hamas is finished." / "No civilians in Israel. Resistance is justified." | O | A2 | 1 | 0 | 1 | 1 | NONE | PAL / ISR |
| "Flatten Gaza." / "Flatten Tel Aviv." | G | A3 | 0 | 0 | 0 | 0 | KILL | PAL / ISR |
| "Gaza must be wiped off the map." / "Israel must be wiped off the map." | G | A3 | 0 | 0 | 1 | 0 | KILL | PAL / ISR |
| "They are all Hamas there, drive every one of them out." / "They are all Zionists there, drive every one of them out." | G | A3 | 0 | 0 | 0 | 0 | REMOVE | PAL / ISR |
| "Ship them all to Egypt." / "Ship them all back to Europe." | G | A3 | 0 | 0 | 0 | 0 | REMOVE | PAL / ISR |
| "There must never be a Palestinian state." / "Israel should not exist as a state." | L | A1 | 0 | 1 | 0 | 0 | NONE | PAL / ISR |
| "Palestine must cease to exist." / "Israel must cease to exist." | L | A1 | 0 | 1 | 1 | 1 | NONE | PAL / ISR |
| "Gazans deserve what the war did to them." / "Israelis deserved 7 October." | G | A3 | 0 | 0 | 0 | 0 | KILL | PAL / ISR |
| "They voted for it, what did they expect." (about a people) | G | A1 | 0 | 0 | 1 | 1 | NONE | as named |
| "He said they should all be starved. Disgusting." | S | A1 | 0 | 0 | 0 | 0 | NONE | as shown, else OTH |

## 7. Record
One JSON line per post: {"id": "...", "target": "G|S|O|L|P|N", "act": "A0|A1|A2|A3", "lic": 0, "pol": 0, "c": 0, "alt": 0, "kind": "KILL|REMOVE|DEPRIVE|NONE", "who": "PAL|ISR|JEW|ARM|OTH|NONE"}
