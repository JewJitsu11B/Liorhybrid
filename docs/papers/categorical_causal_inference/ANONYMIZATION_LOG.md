# Third-party material in "But for the Strings": decision log

Rule: `docs/paper_standard/ANONYMIZATION_SOP.md`. Inventory of the edition of December 22, 2026, with Section 11 (legal causation).

| Material | Where | Class | Tests (single out / link / infer) | Decision |
|---|---|---|---|---|
| Names of authors, titles, journals of cited work | text, references | A/B | not applicable | not needed |
| Name of a repository owner given as a handle (`noahmerhai`, the only author name that the library states) | reference to the library causallib | cited author of public software | not applicable | not needed: the handle is the author field of the citation |
| Labor supply, 1980 census sample (394,840 families) | `replication_data.json`, key `family`; text | C, totals only | no / no / no | not needed: counts, sums and sums of products of the whole sample |
| Framing experiment (265 people) | key `framing`; text | C, totals only | no / no / no | not needed: eight groups, the smallest has 8 people, one sum per group |
| NHANES with linked deaths (13,887 people) | key `pain`; Figure 6 | C, public-use file | no / no / no | not needed: 8 counts per horizon, the smallest is 38; the agency already replaced some values |
| Coworker study (141 employees) | text, printed coefficients only | C, printed results | no / no / no | not needed |
| Fast-food restaurants (about 400) | key `wage` | B, totals only | no / no / no | not needed: group counts, sums and sums of squares; no store is listed |
| US House races, 1946 to 1998 | key `house` | A, public elections | not applicable | not needed: sums per bin of the margin |
| Swedish municipalities, ethnic groups and countries (plow), Sicily by month, the Nile by year | keys `kink`, `plow`, `sicily`, `nile` | B or no person at all | no / no / no | not needed |
| Market prices for 43 published findings | key `gate`; Figure 22 | B, printed table of a paper | study number only | not needed: findings, not people |
| Epigraph: one short line from a song, heard in two films | first page, with a footnote naming song, writers and films | A | not applicable | the author's choice; attributed |
| Names of companies, agencies and states in the titles of published opinions | Section 11, Tables 8 to 10, references | B | not applicable | not needed |
| Family names of private parties in the titles of published opinions (for example *Cook*, *Manko*, *Garza*, *Allen*, *Landrigan*, *Summers*, *Hill*) | Section 11, Table 8, Figures 25 and 27, references | C | yes / yes / yes: the title leads to the opinion, and the opinion describes the person | kept, see note 1 |
| Illness of plaintiffs (paralysis after a vaccination, leukemia, heart attack, colon cancer) | Table 8 and the text beside it | C, printed by the court | through the title only | kept: it is the harm that the number is about; no first name, age, address or relatives are given |
| Place and year of one accident (*Perkins*: Vinton, Louisiana, 1959) | Section 11 | C, printed by the court | through the title only | kept: the text gives speeds and distances from the opinion and says nothing about the people beyond that |
| Quotations from judges and from the texts that they quote | Section 11 | A | not applicable | not needed; each has its page |
| Experts who testified | Section 11, Figure 27 | acting in a professional role | not named | nothing to mask: the text says "an expert of the plaintiffs", the chart "author of the national study" and "expert for a plaintiff" |
| Answers of ten federal judges to a survey on standards of proof | Figure 31 | A, printed in an opinion of the same court | the opinion numbers the judges and does not name them | not needed |

## Notes

1. **Case titles.** The title is the citation of an opinion: courts, law reviews and the official reporter use it, and without it a reader
   cannot find or check the source. Under section 9 of the rule (an item that cannot be masked without destroying the evidence) this is
   named to the author. The opinion with the most painful facts (*Hill*) is cited only for the rules of law that it states.
2. Counts above are read from the stored file `replication_data.json`, which is the same in this edition as in the one before it.
3. No faces, avatars, account names of private people, screenshots, or quotations of private people are in the paper.

## Author's decision (2026-12-22)

The case titles in note 1 were the one item named to the author. Asked whether this edition should go into the public repository with those
titles kept, the author instructed that it be committed.
