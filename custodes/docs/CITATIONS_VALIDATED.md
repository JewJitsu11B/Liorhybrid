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

### But for the Strings, Section 5 (2026-12-23)

Bibliographic data were read at Crossref; full texts were not read. Exceptions are named in the source column.

| key | reference | status | checked | claim it supports | source | date |
| --- | --- | --- | --- | --- | --- | --- |
| `chamberlin1890method` | T. C. Chamberlin, The method of multiple working hypotheses, Science ns-15(366) (1890) 92-96, doi:10.1126/science.ns-15.366.92 | validated | `E V D` | keeping several hypotheses at once | Crossref | 2026-12-23 |
| `platt1964strong` | J. R. Platt, Strong inference, Science 146(3642) (1964) 347-353, doi:10.1126/science.146.3642.347 | validated | `E V D` | eliminating among hypotheses | Crossref | 2026-12-23 |
| `collier2011understanding` | D. Collier, Understanding process tracing, PS: Political Science & Politics 44(4) (2011) 823-830, doi:10.1017/S1049096511001429 | validated | `E V D` | the tests of process tracing | Crossref | 2026-12-23 |
| `mahoney2012logic` | J. Mahoney, The logic of process tracing tests in the social sciences, Sociological Methods & Research 41(4) (2012) 570-597, doi:10.1177/0049124112437709 | validated | `E V D` | hoop test, smoking gun, straw in the wind (named in the abstract) | Crossref | 2026-12-23 |
| `vanevera1997guide` | S. Van Evera, Guide to Methods for Students of Political Science, Cornell University Press (1997) | validated | `E` | source of the four tests, credited by mahoney2012logic; the book itself was not looked at | the reference in mahoney2012logic | 2026-12-23 |
| `fairfield2017explicit` | T. Fairfield and A. E. Charman, Explicit Bayesian analysis for process tracing, Political Analysis 25(3) (2017) 363-380, doi:10.1017/pan.2017.14 | validated | `E V D` | Bayesian updating for process tracing | Crossref | 2026-12-23 |
| `humphreys2015mixing` | M. Humphreys and A. M. Jacobs, Mixing methods: a Bayesian approach, American Political Science Review 109(4) (2015) 653-673, doi:10.1017/S0003055415000453 | validated | `E V D` | combining cases with statistics | Crossref | 2026-12-23 |
| `reiter1987theory` | R. Reiter, A theory of diagnosis from first principles, Artificial Intelligence 32(1) (1987) 57-95, doi:10.1016/0004-3702(87)90062-2 | validated | `E V D` | withdrawals that meet every smallest conflict | Crossref | 2026-12-23 |
| `doyle1979truth` | J. Doyle, A truth maintenance system, Artificial Intelligence 12(3) (1979) 231-272, doi:10.1016/0004-3702(79)90008-0 | validated | `E V D` | programs that record what a conclusion rests on | Crossref | 2026-12-23 |
| `dekleer1986assumption` | J. de Kleer, An assumption-based TMS, Artificial Intelligence 28(2) (1986) 127-162, doi:10.1016/0004-3702(86)90080-9 | validated | `E V D` | the same, with sets of assumptions | Crossref | 2026-12-23 |
| `nerode1958linear` | A. Nerode, Linear automaton transformations, Proceedings of the American Mathematical Society 9(4) (1958) 541-544, doi:10.1090/S0002-9939-1958-0135681-9 | validated | `E V D` | two pasts are the same if no future tells them apart | Crossref | 2026-12-23 |
| `ambrose1953theorem` | W. Ambrose and I. M. Singer, A theorem on holonomy, Transactions of the American Mathematical Society 75(3) (1953) 428-443, doi:10.1090/S0002-9947-1953-0063739-1 | validated | `E V D` | holonomy as a notion of geometry | Crossref | 2026-12-23 |
| `mcdermott1980nonmonotonic` | D. McDermott and J. Doyle, Non-monotonic logic I, Artificial Intelligence 13(1-2) (1980) 41-72, doi:10.1016/0004-3702(80)90012-0 | validated | `E V D` | further input can undo a conclusion | Crossref | 2026-12-23 |
| `darwiche1997logic` | A. Darwiche and J. Pearl, On the logic of iterated belief revision, Artificial Intelligence 89(1-2) (1997) 1-29, doi:10.1016/S0004-3702(96)00038-0 | validated | `E V D` | repeated revision takes more than the present beliefs | Crossref | 2026-12-23 |
| `kurlychek2006scarlet` | M. C. Kurlychek, R. Brame and S. D. Bushway, Scarlet letters and recidivism, Criminology & Public Policy 5(3) (2006) 483-504, doi:10.1111/j.1745-9133.2006.00397.x | validated | `E V D C` | risk of those with a record approaches that of those without and stays higher (abstract, as given by OJP/NCJRS) | Crossref; the abstract at OJP | 2026-12-23 |
| `fre609` | Federal Rules of Evidence, Rule 609(b), law.cornell.edu/rules/fre/rule_609 | validated | `E C` | ten years from conviction or release from confinement, whichever is later | the text at Cornell LII | 2026-12-23 |
