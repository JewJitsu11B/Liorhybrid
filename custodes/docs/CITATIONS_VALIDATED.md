# Citation ledger (custodes)

Read this before validating any citation. A row marked `validated` is finished: do not re-derive its DOI,
re-confirm its page range, or re-argue that it supports the claim it is attached to. Validate only rows that
are missing or marked `inherited` or `unresolved`, then append.

**One writer.** A multi-agent run appends from its integration step (or the one step named as the ledger's
writer) only, never from each agent in parallel.

**Status.** `validated` = checked against the actual source (or its publisher or bibliographic record).
`inherited` = carried in a certificate sidecar but never independently checked. `unresolved` = submitted for
validation and nobody could confirm it; it stays unresolved and does not get promoted. `rejected` = checked and
wrong; the row stays so nobody re-adds it.
`validated (record)` = only the bibliographic record was compared (a register, a publisher's page); the text of the
source was not read, and the row says so (used from step 13c on).

**Checked** records what was actually confirmed, not that someone looked: `E` exists as described,
`V` volume/issue/year/pages correct, `D` DOI resolves, `C` supports the specific claim it is cited for,
`P` the cited page or chapter range is right. A code left out was not confirmed.

The **reference** column holds the corrected text; where it differs from what the sidecars carry, the
difference is written up under "Corrections" below the table. Certificate sidecars (`python/corpus/*/
*.meta.toml`) still carry `citation_status = "inherited"` or `"unvalidated"`; changing them is the corpus
generators' job (integration request of step 18).

---

## v0.1.8.1 certificate families (step 18 pass, 2026-12-18)

Method: one Crossref query per reference where a DOI exists (`https://api.crossref.org/works`), publisher and
library records otherwise; sources listed per row.

### Coalitions (`python/corpus/coop`)

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `shapley1971` | L. S. Shapley, Cores of convex games, International Journal of Game Theory 1(1) (1971) 11-26, doi:10.1007/BF01753431 | validated | `E V D C` | the Shapley value of every convex game is in the core (`convex_shapley_in_core`) | Crossref | 2026-12-18 |
| `maschler2013` | M. Maschler, E. Solan and S. Zamir, Game Theory, Cambridge University Press, 2013, chapter 17 "The core", pp. 686-747, doi:10.1017/CBO9780511794216 (chapter doi:10.1017/CBO9780511794216.018) | validated | `E V D P` | the glove game; chapter 17 is the core (`glove_one_left_two_right`) | Crossref; Cambridge index | 2026-12-18 |
| `vnm1944` | J. von Neumann and O. Morgenstern, Theory of Games and Economic Behavior, Princeton University Press, 1944 (60th anniversary edition 2007, doi:10.1515/9781400829460) | validated | `E V C` | the three-person majority game as a standard example (`majority_three_empty`) | Crossref | 2026-12-18 |
| `bondareva1963` | O. N. Bondareva, Some applications of linear programming methods to the theory of cooperative games, Problemy Kibernetiki 10 (1963) 119-139 (in Russian) | validated | `E V C` | Bondareva-Shapley: the core is nonempty iff the game is balanced | secondary records only (the original not seen) | 2026-12-18 |
| `shapley1967` | L. S. Shapley, On balanced sets and cores, Naval Research Logistics Quarterly 14(4) (1967) 453-460, doi:10.1002/nav.3800140404 | validated | `E V D C` | Bondareva-Shapley, as above | Crossref | 2026-12-18 |

### Moderation (`python/corpus/moderation`)

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `baron1986` | R. M. Baron and D. A. Kenny, The moderator-mediator variable distinction in social psychological research: Conceptual, strategic, and statistical considerations, J. Pers. Soc. Psychol. 51(6) (1986) 1173-1182, doi:10.1037/0022-3514.51.6.1173 | validated | `E V D C` | the notion of a moderator variable | Crossref | 2026-12-18 |
| `vanderweele2009` | T. J. VanderWeele, On the distinction between interaction and effect modification, Epidemiology 20(6) (2009) 863-871, doi:10.1097/EDE.0b013e3181ba333c | validated | `E V D C` | interaction versus effect modification | Crossref | 2026-12-18 |
| `manski1990` | C. F. Manski, Nonparametric bounds on treatment effects, American Economic Review 80(2) (Papers and Proceedings) (1990) 319-323 | validated | `E V C` | bounds without point identification | EconBiz; NBER t0259 (no DOI) | 2026-12-18 |

### Collective decision (`python/corpus/voting`)

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `gibbard1973` | A. Gibbard, Manipulation of voting schemes: a general result, Econometrica 41(4) (1973) 587-601, doi:10.2307/1914083 | validated | `E V D C` | Gibbard-Satterthwaite (`borda_manipulation`, the theorem, not certified) | Crossref (first page only; end page 601 not confirmed) | 2026-12-18 |
| `satterthwaite1975` | M. A. Satterthwaite, Strategy-proofness and Arrow's conditions: Existence and correspondence theorems for voting procedures and social welfare functions, Journal of Economic Theory 10(2) (1975) 187-217, doi:10.1016/0022-0531(75)90050-2 | validated | `E V D C` | as above | Crossref | 2026-12-18 |
| `borda1781` | J.-C. de Borda, Mémoire sur les élections au scrutin, Histoire de l'Académie royale des sciences, année 1781, Paris, Imprimerie royale, 1784, pp. 657-665 | validated | `E V C` | the Borda count; the Borda winner can differ from the Condorcet winner | Pulskamp translation; MAA Convergence (no DOI) | 2026-12-18 |
| `saari1995` | D. G. Saari, Basic Geometry of Voting, Springer, Berlin, 1995, doi:10.1007/978-3-642-57748-2 | validated | `E V D C` | textbook form of Borda against Condorcet, and of Copeland | Crossref | 2026-12-18 |
| `condorcet1785` | M. J. A. N. de Caritat, marquis de Condorcet, Essai sur l'application de l'analyse à la probabilité des décisions rendues à la pluralité des voix, Paris, Imprimerie royale, 1785 | validated | `E V C` | the Condorcet paradox (`condorcet_paradox_no_winner`) | French defence ministry digital library record; Pulskamp | 2026-12-18 |
| `copeland1951` | A. H. Copeland, A reasonable social welfare function, mimeo, Seminar on Applications of Mathematics to the Social Sciences, University of Michigan, Ann Arbor, 1951 | unresolved | `E` (secondary record only) | the Copeland rule (`copeland_tie`); cite through a secondary source | BibBase record; no primary text or holding found | 2026-12-18 |

### Minimal infeasibility (`python/corpus/iis`)

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `beale1955` | E. M. L. Beale, Cycling in the dual simplex algorithm, Naval Research Logistics Quarterly 2(4) (1955) 269-275, doi:10.1002/nav.3800020406 | validated | `E V D C` | Beale's cycling program (`beale_objective_cut`) | Crossref | 2026-12-18 |
| `gleeson1990` | J. Gleeson and J. Ryan, Identifying minimally infeasible subsystems of inequalities, ORSA Journal on Computing 2(1) (1990) 61-63, doi:10.1287/ijoc.2.1.61 | validated | `E V D C` | method for finding an IIS | Crossref | 2026-12-18 |
| `chinneck1991` | J. W. Chinneck and E. W. Dravnieks, Locating minimal infeasible constraint sets in linear programs, ORSA Journal on Computing 3(2) (1991) 157-168, doi:10.1287/ijoc.3.2.157 | validated | `E V D C` | the deletion filter | Crossref | 2026-12-18 |
| `kleeminty1972` | V. Klee and G. J. Minty, How good is the simplex algorithm?, in O. Shisha (ed.), Inequalities III, Academic Press, New York, 1972, pp. 159-175 | validated | `E V P C` | the Klee-Minty cube (`klee_minty_3_objective_cut`) | bibliographic records (no DOI) | 2026-12-18 |
| `chvatal1983` | V. Chvátal, Linear Programming, W. H. Freeman, New York, 1983 | unresolved | `E V` | the scaling 100 x0 + 10 x1 + x2 of the Klee-Minty cube; the page of the book was not checked | reviews (Networks 1985, Math. Comp. 1984); a course handout attributes the variant | 2026-12-18 |

### Marginal problems (`python/corpus/marginal`)

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `frechet1951` | M. Fréchet, Sur les tableaux de corrélation dont les marges sont données, Annales de l'Université de Lyon, 3e série, Section A, 14 (1951) 53-77 | validated | `E V C` | two-way bounds max(0, a + b - 1) <= P(A and B) <= min(a, b) | Numdam; Nataf (1962) reference list (no DOI) | 2026-12-18 |
| `hoeffding1940` | W. Hoeffding, Masstabinvariante Korrelationstheorie, Schriften des Mathematischen Instituts und des Instituts für Angewandte Mathematik der Universität Berlin 5(3) (1940) 179-233 | validated | `E V C` | the same bounds (the sidecars cite "W. Hoeffding (1940)" with no title) | arXiv 0906.4013 reference list; Springer reprint record | 2026-12-18 |
| `hailperin1965` | T. Hailperin, Best possible inequalities for the probability of a logical function of events, American Mathematical Monthly 72(4) (1965) 343-359, doi:10.1080/00029890.1965.11970533 | validated | `E V D C` | bounds on events as linear programs | Crossref | 2026-12-18 |
| `vorobev1962` | N. N. Vorob'ev, Consistent families of measures and their extensions, Theory of Probability and Its Applications 7(2) (1962) 147-163, doi:10.1137/1107014 | validated | `E V D C` | a pairwise-consistent family on a cyclic cover need not extend to a joint law | Crossref | 2026-12-18 |
| `specker1960` | E. Specker, Die Logik nicht gleichzeitig entscheidbarer Aussagen, Dialectica 14(2-3) (1960) 239-246, doi:10.1111/j.1746-8361.1960.tb00422.x | validated | `E V D C` | the three-variable example, any two jointly consistent, all three not (the sidecars cite "E. Specker (1960)" with no title) | Crossref | 2026-12-18 |

### Corrections to the sidecar text

- `satterthwaite1975`: the sidecars drop the subtitle ("Existence and correspondence theorems for voting
  procedures and social welfare functions").
- `borda1781`: the sidecars give no pages; the memoir is pp. 657-665 of the volume for the year 1781, printed
  in 1784. The start page is confirmed in several records, the end page by one (Pulskamp's translation).
- `baron1986`: the sidecars drop the subtitle ("Conceptual, strategic, and statistical considerations").
- `shapley1971`, `beale1955`, `vorobev1962`: the issue numbers (1, 4 and 2) can be added.
- `hoeffding1940`, `specker1960`: the sidecars name author and year only; the full references are above.
  Specker's issue is printed as the double number 54/55 (volume 14, numbers 2-3).

### Not confirmed

- `copeland1951` is an unpublished seminar mimeo: no primary text or library holding was found, so it stays
  cited through a secondary source (Saari 1995, as the sidecar already says).
- `chvatal1983`: the book exists as cited; the specific scaling was attributed to it only by a course handout,
  not checked on the book's own page.
- `maschler2013`: the chapter and its pages are confirmed; the page of the glove example in the 2013 edition
  was not (the index consulted is the 2020 edition's), so `C` is left out.
- `gibbard1973`: Crossref records the first page only; the end page 601 is as cited but not confirmed.

### Boolean certificates, F3b (`python/corpus/sat`; step 18 pass s18c, 2026-12-18)

Only the three references the F3b sidecars carry as `inherited` or `unvalidated` were checked; nothing above was
re-validated.

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `arrow1951` | K. J. Arrow, Social Choice and Individual Values, Wiley, New York, 1951 (Cowles Commission Monograph 12); 3rd edition Yale University Press, doi:10.12987/9780300186987 | validated | `E V D` | Arrow's general theorem, cited in the scope text of `B.arrow_base` only (never certified) | Crossref (the Yale edition record); the 1951 edition through its 1951 review, Economica 18(72), doi:10.2307/2549613 | 2026-12-18 |
| `tanglin2009` | P. Tang and F. Lin, Computer-aided proofs of Arrow's and other impossibility theorems, Artificial Intelligence 173(11) (2009) 1041-1053, doi:10.1016/j.artint.2009.02.005 | validated | `E V D` | the SAT encoding of the base case and the reduction from the base case (2 voters, 3 alternatives) to the general theorem | Crossref; OpenAlex (pages) | 2026-12-18 |
| `cookreckhow1979` | S. A. Cook and R. A. Reckhow, The relative efficiency of propositional proof systems, Journal of Symbolic Logic 44(1) (1979) 36-50, doi:10.2307/2273702 | validated | `E V D` | the pigeonhole formulas as a proof-complexity benchmark (`pigeonhole_4_3`, constructed) | Crossref | 2026-12-18 |

Not confirmed (F3b):

- `C` is left out of all three rows: the publisher pages of Tang and Lin returned HTTP 403 and no abstract is in
  Crossref, Semantic Scholar or OpenAlex, so the reduction lemma was not read in the source; Arrow's book and
  Cook and Reckhow were confirmed bibliographically only. The claims are the standard readings of these works.
- `arrow1951`: Crossref holds no record of the 1951 Wiley first edition; its existence and year rest on the 1951
  review in Economica.
- The sidecars (`python/corpus/sat/*.meta.toml`, written by `python/gen_sat_corpus.py`) still say "unvalidated";
  updating them is the generator's job (step 14's files).

---

## Field manual rev. 20: abduction (2026-12-23)

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `fischer2001` | H. R. Fischer, Abductive reasoning as a way of worldmaking, Foundations of Science 6(4) (2001) 361-383, doi:10.1023/A:1011671106610 | validated | `E V D` | abduction as inference to an explanation | Crossref | 2026-12-23 |
| `flachkakas2000` | P. A. Flach and A. C. Kakas, Abductive and inductive reasoning: background and issues, in Abduction and Induction, Springer (2000) 1-27, doi:10.1007/978-94-017-0606-3_1 | validated | `E V D P` | abduction as inference to an explanation | Crossref | 2026-12-23 |
| `douven_sep` | I. Douven, Abduction, Stanford Encyclopedia of Philosophy, https://plato.stanford.edu/entries/abduction/ | validated | `E C` | Neptune inferred from the orbit of Uranus; the bad lot | the entry itself | 2026-12-23 |
| `usc1111` | 18 U.S.C. 1111(a), Murder, https://www.law.cornell.edu/uscode/text/18/1111 | validated | `E C` | murder as unlawful killing with malice aforethought | the text at Cornell LII | 2026-12-23 |
| `winship1970` | In re Winship, 397 U.S. 358 (1970), https://www.law.cornell.edu/supremecourt/text/397/358 | validated | `E C` | every fact necessary to constitute the crime has to be proven | the opinion at Cornell LII | 2026-12-23 |
| `freuder1978` | E. C. Freuder, Synthesizing constraint expressions, Communications of the ACM 21(11) (1978) 958-966, doi:10.1145/359642.359654 | validated | `E V D C` | constraint networks | Crossref, with abstract | 2026-12-23 |
| `reiter1987` | R. Reiter, A theory of diagnosis from first principles, Artificial Intelligence 32(1) (1987) 57-95, doi:10.1016/0004-3702(87)90062-2 | validated | `E V D C` | a published method for smallest explanations | Crossref; restated in greiner1989 | 2026-12-23 |
| `greiner1989` | R. Greiner, B. A. Smith and R. W. Wilkerson, A correction to the algorithm in Reiter's theory of diagnosis, Artificial Intelligence 41(1) (1989) 79-88, doi:10.1016/0004-3702(89)90079-9 | validated | `E V D C` | the method of reiter1987 could miss diagnoses | Crossref; the conference version's abstract | 2026-12-23 |
| `eitergottlob1995` | T. Eiter and G. Gottlob, The complexity of logic-based abduction, Journal of the ACM 42(1) (1995) 3-42, doi:10.1145/200836.200838 | validated | `E V D C` | abduction is in general harder than deduction | Crossref, with abstract | 2026-12-23 |
| `vanfraassen1989` | B. C. van Fraassen, Laws and Symmetry, Oxford University Press (1989), doi:10.1093/0198248601.001.0001 | validated | `E V D C` | the bad lot, as cited by douven_sep; the book itself not read | Crossref; the SEP entry | 2026-12-23 |
| `baumsheehan1997` | R. Baum and W. Sheehan, In Search of Planet Vulcan, Plenum (1997), doi:10.1007/978-1-4899-6100-6 | validated | `E V D` | the search for Vulcan; the book itself not read, the facts read in an encyclopedia article | Crossref | 2026-12-23 |

---

## Field manual rev. 20: the history of a case (2026-12-23)

Bibliographic data were read at Crossref; full texts were not read.

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `doyle1979truth` | J. Doyle, A truth maintenance system, Artificial Intelligence 12(3) (1979) 231-272, doi:10.1016/0004-3702(79)90008-0 | validated | `E V D P` | records of what a conclusion rests on | Crossref | 2026-12-23 |
| `dekleer1986assumption` | J. de Kleer, An assumption-based TMS, Artificial Intelligence 28(2) (1986) 127-162, doi:10.1016/0004-3702(86)90080-9 | validated | `E V D P` | records of what a conclusion rests on | Crossref | 2026-12-23 |
| `nerode1958linear` | A. Nerode, Linear automaton transformations, Proceedings of the American Mathematical Society 9(4) (1958) 541-544, doi:10.1090/S0002-9939-1958-0135681-9 | validated | `E V D P` | two pasts are the same if no future tells them apart | Crossref | 2026-12-23 |
| `ambrose1953theorem` | W. Ambrose and I. M. Singer, A theorem on holonomy, Transactions of the American Mathematical Society 75(3) (1953) 428-443, doi:10.1090/S0002-9947-1953-0063739-1 | validated | `E V D P` | holonomy as a notion of geometry | Crossref | 2026-12-23 |

## v0.1.9 families (step 13c, 2026-12-23)

Method: one Crossref record per reference that has a DOI, read as text, and the pages named per row. The texts of the
papers and books were **not read**; where `C` stands in a row, the row names the page through which the content was
compared, and that page is not the source itself. The court opinions were read at the cited pages.

### Games and signaling (`python/corpus/signaling`, `heldout`, `evolution`)

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `lewis1969` | D. Lewis, Convention: A Philosophical Study, Harvard University Press, Cambridge, Mass., 1969 (reissue Wiley, 2002, doi:10.1002/9780470693711) | validated (record) | `E V D C` | games of common interest in which one side knows the state and sends a signal (the `common` game) | Crossref (the 2002 reissue only); the 1969 edition and the content through the entry "Convention" of the Stanford Encyclopedia of Philosophy | 2026-12-23 |
| `crawfordsobel1982` | V. P. Crawford and J. Sobel, Strategic information transmission, Econometrica 50(6) (1982) 1431-1451, doi:10.2307/1913390 | validated (record) | `E V D P C` | a better informed sender whose interests differ from the receiver's (the `conflict` game is constructed after it) | Crossref (first page only); pages and abstract on the page of the Econometric Society | 2026-12-23 |
| `selten1975` | R. Selten, Reexamination of the perfectness concept for equilibrium points in extensive games, International Journal of Game Theory 4(1) (1975) 25-55, doi:10.1007/BF01766400 | validated (record) | `E V D P C` | perfect equilibrium as a limit of completely mixed profiles to each of which every part is a best reply | Crossref; content through the Wikipedia article "Trembling hand perfect equilibrium", which cites this paper | 2026-12-23 |
| `maynardsmith1982` | J. Maynard Smith, Evolution and the Theory of Games, Cambridge University Press, 1982, doi:10.1017/CBO9780511806292 | validated (record) | `E V D C` | the notion of an evolutionarily stable strategy, and that the mixture in the hawk-dove game is one | Crossref with the publisher's description; the game through the Wikipedia article "Evolutionarily stable strategy" | 2026-12-23 |
| `monderershapley1996` | D. Monderer and L. S. Shapley, Potential games, Games and Economic Behavior 14(1) (1996) 124-143, doi:10.1006/game.1996.0044 | validated (record) | `E V D P` | exact potentials; the test over closed paths of four deviations (`matching_pennies`) | Crossref | 2026-12-23 |
| `rosenthal1973` | R. W. Rosenthal, A class of games possessing pure-strategy Nash equilibria, International Journal of Game Theory 2(1) (1973) 65-67, doi:10.1007/BF01737559 | validated (record) | `E V D P C` | congestion games have an exact potential (`two_roads`, `three_drivers` are constructed after it) | Crossref; content through the Wikipedia article "Potential game" | 2026-12-23 |

### Exposure (`python/corpus/exposure`)

The first two stand in the key `context` of two sidecars, as reading and not as support of a certificate. The other four
come from the brief of the step and are cited nowhere in this repository.

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `sharpley1984` | C. F. Sharpley, Predicate matching in NLP: A review of research on the preferred representational system, Journal of Counseling Psychology 31(2) (1984) 238-248, doi:10.1037/0022-0167.31.2.238 | validated (record) | `E V D P` | none; context | Crossref | 2026-12-23 |
| `witkowski2010` | T. Witkowski, Thirty-Five Years of Research on Neuro-Linguistic Programming. NLP Research Data Base. State of the Art or Pseudoscientific Decoration?, Polish Psychological Bulletin 41(2) (2010) 58-66, doi:10.2478/v10059-010-0008-0 | validated (record) | `E V D` | none; context | Crossref; journal page of the Polish Academy of Sciences (neither gives pages) | 2026-12-23 |
| `dixon1986` | P. N. Dixon, G. D. Parr, D. Yarbrough and M. Rathael, Neurolinguistic Programming as a Persuasive Communication Technique, Journal of Social Psychology 126(4) (1986) 545-550, doi:10.1080/00224545.1986.9713623 | validated (record) | `E V D P` | not cited | Crossref | 2026-12-23 |
| `bandlergrinder1979` | R. Bandler and J. Grinder, Frogs into Princes: Neuro Linguistic Programming, Real People Press, 1979 | validated (record) | `E V` | not cited; that a phobia is removed in one session was not found for this book | booksellers' records (ISBN 0-911226-19-2; no DOI) | 2026-12-23 |
| `moineherd1984` | D. J. Moine and J. H. Herd, Modern Persuasion Strategies: The Hidden Advantage in Selling, Prentice-Hall, Englewood Cliffs, N.J., 1984 | validated (record) | `E V` | not cited | Open Library, which names Moine only; Herd through records of a later audiobook (no DOI) | 2026-12-23 |
| `moine1982` | D. J. Moine, To Trust, Perchance to Buy, Psychology Today, August 1982, 51-54 | unresolved | none | not cited | two searches found no record; the reference list named in the brief answered HTTP 403 | 2026-12-23 |

### Court opinions (`lean/Custodes/Legal`)

Read in the text of the Caselaw Access Project (static.case.law), which marks the pages of the reports: the opinions of the
Supreme Court in the copies saved in step LG on 2026-12-22, Lott on its page there. `P` = the cited pages hold what the
module says of them.

| key | reference | status | checked | claim it supports | source | date |
|---|---|---|---|---|---|---|
| `anderson1986` | Anderson v. Liberty Lobby, Inc., 477 U.S. 242 (1986), at 252 to 255 | validated | `E V P C` | degrees of proof (252 to 255); credibility and weight are for the jury (255); Burden, Testimony | static.case.law/us/477 | 2026-12-23 |
| `crawford2004` | Crawford v. Washington, 541 U.S. 36 (2004), at 61 | validated | `E V P C` | the quoted words on how reliability is to be assessed; Challenge | static.case.law/us/541 | 2026-12-23 |
| `melendezdiaz2009` | Melendez-Diaz v. Massachusetts, 557 U.S. 305 (2009), at 311 n.1 | validated | `E V P C` | the prosecution establishes the chain of custody, not everyone must be called, gaps go to weight; Custody | static.case.law/us/557 | 2026-12-23 |
| `lott1988` | United States v. Lott, 854 F.2d 244 (7th Cir. 1988), at 250 | validated | `E V P C` | the passage that Melendez-Diaz quotes; Custody | static.case.law/f2d/854, through a reading tool that reports the text; the quoted words themselves in Melendez-Diaz | 2026-12-23 |
| `murray1988` | Murray v. United States, 487 U.S. 533 (1988), at 537, 539, 542 | validated | `E V P C` | independent source (537, 542), inevitable discovery (539); Evidence | static.case.law/us/487 | 2026-12-23 |
| `wongsun1963` | Wong Sun v. United States, 371 U.S. 471 (1963), at 487, 488, 491 | validated | `E V P C` | fruit by exploitation and not by "but for" alone (487 to 488), attenuation (487, 491); Evidence | static.case.law/us/371 | 2026-12-23 |
| `greenwich1994` | Director, OWCP v. Greenwich Collieries, 512 U.S. 267 (1994), at 272 | validated | `E V P C` | burden of persuasion and burden of production; Burden | static.case.law/us/512 | 2026-12-23 |
| `schaffer2005` | Schaffer v. Weast, 546 U.S. 49 (2005), at 56 to 58 | validated | `E V P C` | the default rule (56, 58) and its exceptions (57); Burden | static.case.law/us/546 | 2026-12-23 |
| `winship1970` | In re Winship, 397 U.S. 358 (1970), at 364 | validated | `E V P C` | proof beyond a reasonable doubt; Burden | static.case.law/us/397 | 2026-12-23 |
| `paroline2014` | Paroline v. United States, 572 U.S. 434 (2014), at 444, 451 | validated | `E V P C` | the two assertions in proximate cause (444); the treatise on several acts (451, Prosser and Keeton); Causation | static.case.law/us/572 | 2026-12-23 |
| `pierce1988` | Pierce v. Underwood, 487 U.S. 552 (1988), at 558 | validated | `E V P C` | the three standards of review; Appeal | static.case.law/us/487 | 2026-12-23 |
| `salve1991` | Salve Regina College v. Russell, 499 U.S. 225 (1991), at 231 | validated | `E V P C` | questions of law are reviewed de novo (the case is about state law); Appeal | static.case.law/us/499 | 2026-12-23 |

### Notes (step 13c)

- No citation in the texts was found wrong. The sidecars leave out the subtitle of `witkowski2010`, the publisher of
  `lewis1969` and the issue numbers of `selten1975`, `monderershapley1996` and `rosenthal1973`.
- `monderershapley1996`: `C` is left out. The sidecar of `matching_pennies` names the paper as its source; that this game
  stands in the paper was not checked. The certificate does not depend on it.
- `witkowski2010`: the pages 58-66 are as cited; a search result repeats them, no register read here does.
- The rules cited beside the opinions (Fed. R. Evid. 104 and 402, Fed. R. Civ. P. 52) have no row; they were not part of
  this pass.
- The sidecars still say "unvalidated"; changing them is the generators' job, as above.
