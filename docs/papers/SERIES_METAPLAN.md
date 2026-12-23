# Epistemic Distance: a research series

**Draft metaplan · revised 21 December 2026 · Sam Leizerman, LIOR Research Initiative**

## 1. The through-line

*Who speaks for a population, how far are they from it, and what crosses the gap?*

Every paper in the series measures, explains, or certifies one part of a single quantity: the
**epistemic distance** between a population and the people, institutions, and machines that
narrate it to others. Gaza and the Irish Troubles are the anchor cases. The construct is meant
to travel to other cases: diaspora nationalism, revolutionary movements, humanitarian advocacy,
foreign influence operations, and political representation in general.

The narrative arc runs in five stages:

1. **Observation (Paper 0).** A wedding in Gaza mocks the war; distant feeds valorize it. Something sits between the two.
2. **Measurement (Papers 1–2).** Turn "something" into a validated, multilingual, error-corrected quantity with honest bounds.
3. **Mechanism (Papers 3–6).** Test competing explanations for the gap: distance itself, algorithms, false provenance, money, and coordinated operations.
4. **History (Paper 7).** The Troubles as a closed case: how a diaspora gap opened, persisted, and was converted into a peace constituency.
5. **Foundations (Paper 8).** The formal and verification layer: what may legitimately be inferred when heterogeneous evidence is glued together, and certificates showing each inference respected those limits.

The series ends where the Troubles ended. The diaspora that financed the war was recruited
into the peace. The practical goal is to know which levers do that.

## 1a. Where the series stands (21 December 2026)

- **Paper 0** is at draft v66d (66 pages): element-level exhibit analysis, two Lean-certified toy models, a
  two-phase pilot with generated numbers (`check_tables.py`, 1510 checks), a bad-faith and delegitimization
  strand (hypotheses D1–D3, Section 2E), and a stated no-near-miss standard for anonymization.
- **Paper 1's instrument has a second version** (codebook Section 6): target and act axes, applied from the
  next coding round only. A first exploratory run on the pilot sample exists (counts only; see the
  subsection on target and act axes).
- **Released or releasable artefacts:** the paper source and checks in the Liorhybrid repository; the
  software and a folder of papers written with it in the custodiet-scientiam repository; an aggregate-only
  Zenodo package (no per-post text or ids, CC BY 4.0, no DOI yet).
- **Not yet done:** native-speaker review of the Arabic and Hebrew renderings; a Hamas-authored corpus and
  an official-statements corpus (needed for the asymmetry premise below); the sequel; Papers 2–9.

## 2. Competing explanations the series must discriminate

The design does not assume any one of these. Each paper is built to tell several of them
apart, and several may hold at once.

| ID | Explanation | Signature that would distinguish it |
|---|---|---|
| E1 | **Cost–distance asymmetry** (structural; no bad faith needed) | Within each side, the gap grows with distance from consequence, at every platform, period and funding level, and symmetrically across sides |
| E2 | **Algorithmic amplification** | Ranked-feed share exceeds organic share; the gap shrinks under chronological feeds |
| E3 | **False provenance / lemons** | Credibility of genuine local dissent falls after exposure to debunked clips |
| E4 | **Foreign institutional funding** | Discourse shifts after large gifts relative to matched institutions, through measurable mediators |
| E5 | **Coordinated influence operations** | Network and timing coordination signatures; attribution by platform takedowns |
| E6 | **Pre-existing ideological selection** | The gap is present before funding and before the war, and tracks pre-war institutional ideology |
| E7 | **Common shock** | Synchronized shifts across all units after geopolitical events, with no cross-sectional differences |
| E8 | **Identity entrepreneurship** (Orwell's transferred nationalism) | Gap concentrated in actors with domestic status returns; insensitive to local facts |

**The coordinate system.** The independent variable of the series is *distance from the
consequences of one's own side's violence*, not political alignment. Alignment conditions the
analysis. Every distance contrast is made within a side, and the side is a moderator whose
interaction with distance is itself a result. Distance has three components that need not
coincide, and each is measured separately:

- **geographic:** proximity to the events;
- **material:** exposure to their costs, such as family in the zone, service, displacement or rocket range;
- **epistemic:** dependence on mediated information rather than direct observation.

A resident of Sderot is geographically close and materially exposed. A diaspora donor with
family in Gaza is geographically distant but materially exposed. The hypothesis predicts
symmetric effects: distant pro-Israeli actors should show elevated T3/T4 relative to local
Israelis, as distant pro-Palestinian actors are predicted to relative to Gazans. If the
distance effect appears on one side only, the asymmetry is not explained by distance. It
becomes the target for E2 (ranking), E4 (funding) and E5 (coordinated operations). The NORAID
case supplies the pre-algorithmic baseline: the distance effect existed before ranking
machines, so E2 is tested as an *accelerant* of a structural asymmetry, not its origin.

**Falsification commitments, recorded before data collection.** For each paper the
pre-registration states the result that would count *against* the motivating hypothesis.
Examples:
- Paper 2: if, holding alignment fixed, T3+T4 prevalence does not rise with distance from consequence on either side, the distance hypothesis is withdrawn. If it rises on one side only, distance is not the explanation of the asymmetry, and the asymmetry is reassigned to E2/E4/E5 for testing.
- Paper 5: if pre-trends explain post-gift differences, E4 is not supported.

## 3. The papers

| # | Working title | Question | Primary methods | Data | Depends on |
|---|---|---|---|---|---|
| 0 | *Each Dollar a Bullet, Each View a Vote* (current draft) | Does a local/distant gap exist, and what shape is it? | Element-by-element exhibit analysis, two toy models (Lean-certified), descriptive quant with a benchmark | User screenshots; Reddit, Telegram; open datasets (wdj1995, GramGrin) | none |
| 1 | **Measuring delegitimization across languages** | Can T1–T6 be measured reliably in Arabic, Hebrew, and English? | Codebook (T1–T6, plus the target and act axes of codebook Section 6 from the next round); two blind human coders per language (κ ≥ 0.7); multilingual classifier; per-language sensitivity/specificity; Rogan–Gladen correction with admissibility; a released benchmark | Stratified multilingual sample, ≥ 600 items per language | 0 |
| 2 | **The distance gradient** | Holding political alignment fixed, does T3+T4 share rise with distance from the costs of one's own side's violence? | Side × distance design (local vs distant within each side, both sides); distance as a vector (geographic, material/cost exposure, epistemic/mediation); alignment as conditioning variable and moderator, not the explanatory variable; T3 split by target before the composite is formed (see the target and act subsection); matched-platform comparisons; multilevel models (post ⊂ author ⊂ community ⊂ platform ⊂ period); partial identification of unobservable populations via monotone (Kan-extension) bounds | Sources that observe author location (a designed survey, or platform-supplied audience data), with Reddit, Telegram and open X corpora as text sources only: Reddit carries no author location, no subreddit is restricted to a country, and flair is not a geotag, so locality is never inferred from subreddit or flair; at minimum four cells: local and distant × pro-Palestinian and pro-Israeli; time-stratified | 1, 8 |
| 3 | **Ranking as an amplifier** | Do ranked feeds amplify T4 relative to organic supply? Does this moderate the distance effect? | Sock-puppet audits with a chronological control; moderation (distance × exposure); test of the toy model's odds law | Audit accounts (platform terms permitting); public trending data | 1 |
| 4 | **A lemons market for dissent** | Does exposure to misdated or coerced dissent clips discount genuine ones? | Pre-registered survey experiment (US, UK, Israel; Arab samples where feasible); heterogeneity by perceived reprisal risk | Panel provider; IRB | 1 |
| 5 | **Gifts and gradients: foreign funding and campus discourse** | Do large foreign gifts (Qatar, Israel, others) predict changes in campus discourse, and through what? | Event study and staggered difference-in-differences; matching on endowment, rank, international share; distributed lags; mediation with Imai–Keele–Tingley sensitivity; moderated mediation IE(A) = α₁(β₂ + β₄A) | Section 117 disclosures (typed: research contract, gift, branch campus); university subreddits; protest counts (Crowd Counting Consortium); course and centre records | 1, 2 |
| 6 | **Coordinated narrative supply** | How much of the distant corpus is coordinated or inauthentic, and on whose behalf? | Coordination detection (co-timing, co-content, account age); network diffusion; matching against attributed takedown lists | Platform takedown disclosures (OpenAI/Meta reports, the goldenowl Iranian-IO list); open corpora | 1 |
| 7 | **The Troubles as a closed case** | How did the Irish-American gap open, persist, and convert to peace? | Historical process tracing; text-as-data on the Irish-American press (1969–98); NORAID filings (FARA), CAIN archives; event study around the 1981 hunger strikes, 1994 ceasefire, 1998 agreement | CAIN, PRONI, FARA, newspaper archives | 1 (codebook adapted) |
| 8 | **Gluing evidence: a categorical theory of admissible inference across observational units** | When may post-, author-, institution-, and event-level evidence be combined, and what bounds survive? | Kan extensions as monotone partial-identification bounds; sheaf gluing and its obstructions for multi-resolution data; string-diagram causal models (interventions as rewrites, mediation as factorization); Lean formalization | Synthetic plus the data from Papers 2 and 5 | Custodiet |
| 9 | **Memory in the feed: Markovian and non-Markovian narrative dynamics** | Is theme prevalence memoryless given its present state, or does it carry memory (path dependence, self-excitation, long-range dependence), and in what state space? | Markov-order selection and order-k vs k+1 likelihood-ratio tests; Chapman–Kolmogorov tests; Hawkes processes with exponential vs power-law kernels; AR vs ARFIMA on corrected log-odds; conditional mutual information and transfer entropy; Kemeny–Snell lumpability; hidden-Markov correction for misclassification | Continuous (not stratified) streams: full Telegram channel histories, dense Reddit windows; event calendars (GDELT via BigQuery, ACLED with a key) | 1, 2, 8 |
| S1 | **Sequel: speakers and legitimacy** (design in `SEQUEL_DESIGN_netanyahu_eisenkot.md`) | Do two office-holders apply delegitimizing devices to external targets and to domestic opponents, and how much is role rather than person? | Same typology for both speakers; Hebrew originals coded from Hebrew; before/after window around a role change; implicit (D1) versus explicit (D2) forms | Primary statements only: parliamentary records, official channels, transcripts | 1 |
| S | Synthesis monograph or review | What drives epistemic distance, and what reduces it? | Meta-analysis across Papers 1–7 and 9 | All | All |

### Paper 9 in detail: memory in the feed

**Why it belongs in the series.** Paper 0's feedback model is a claim about memory: the odds
law makes the log-odds of a theme a random walk with drift log ρ, so each round's share depends
on the whole ranking history only through the current state. That is a first-order Markov
claim, and it is testable. The competing explanations predict different memory signatures:

| Explanation | Memory signature |
|---|---|
| E2 algorithmic amplification | Self-excitation: Hawkes branching ratio near 1; log-odds increments with positive drift; memory carried by the ranker's state |
| E3 lemons / false provenance | Hysteresis: credibility of local dissent does not recover after a debunk; regime dependence on past exposure |
| E5 coordinated operations | Exogenous periodicity and co-timed bursts across accounts; memory that sits in the operator, not the audience |
| E7 common shock | Short memory: synchronized jumps at events, then exponential decay to baseline |
| E8 identity entrepreneurship | Long memory insensitive to local events: low transfer entropy from local to distant corpora |

**The central subtlety: Markov relative to which state?** Every process is Markov in a large
enough state space. So the question is not "Markov or not". It is the *minimal* state, meaning
the order k and the hidden dimension, that makes the observed theme process memoryless. Three
mechanisms create apparent non-Markovianity that is not narrative memory, and each must be
ruled out before memory is attributed to the discourse:

1. **Coarse-graining.** T1–T6 lump a finer state space. A lumped Markov chain is Markov only
   under the Kemeny–Snell lumpability condition, so non-Markov output can be an artifact of the
   codebook. Test the condition on finer sub-codes; formalize lumpability as a functor
   condition (Paper 8).
2. **Misclassification.** A Markov chain observed through a noisy classifier is a hidden Markov
   model, which is not Markov. Fit an HMM with the emission matrix fixed by the validated
   sensitivity and specificity (Paper 1), and test order on the latent chain.
3. **Heterogeneity and nonstationarity.** A mixture of Markov chains is not Markov (the
   mover–stayer result). Level shifts mimic long memory (Diebold–Inoue). Disaggregate by author
   and community, model platform ranking changes as structural breaks, and test long memory
   only within break-free segments.

**Methods.**
- Discrete sequences, per author and per thread: order selection by BIC, Billingsley
  likelihood-ratio tests of order k against k+1, and time-homogeneity tests.
- Chapman–Kolmogorov test: compare the estimated P(2τ) with P(τ)², with a bootstrap band. This
  is the standard test for Markov state models in molecular dynamics, and it carries over
  directly.
- Point processes for post arrivals by theme: Hawkes processes with an exponential kernel (which
  makes the intensity Markov) against a power-law kernel (which does not). The branching ratio is
  reported as a measure of self-excitation.
- Aggregate series of corrected log-odds: AR(p) against ARFIMA(p, d, q). The fractional
  parameter d is the long-memory estimate, with DFA as a robustness check. Generalized-Langevin
  memory-kernel estimation (Mori–Zwanzig) serves as the physics-side cross-check.
- Information-theoretic tests: conditional mutual information I(X_{t+1}; X_{<t} | X_t), which is
  0 under first-order Markov, and transfer entropy between the local and distant corpora, which
  measures how much the distant corpus's future depends on local facts. Transfer entropy is
  labelled predictive, not causal.
- Event studies around the calendar (GDELT, ACLED): decay half-lives after shocks, compared
  across corpora.

**Headline estimand: relaxation time.** After an originating event or amplification stimulus
ends, how long does its narrative effect survive? Estimate the decay of the corrected theme
log-odds after exogenous shocks with a memory-kernel model,
x_{t+1} = A x_t + Σ_{k≥1} K(k) x_{t−k} + B u_t + ε_t, where u_t is the event calendar. Compare
K = 0 (first-order Markov), finite support (order-k Markov), exponential K (finite relaxation
time τ), and power-law K (no characteristic time; fractional dynamics). A finite, short τ that is
equal across corpora supports E7. A longer τ in the distant corpus, or a power-law kernel there
only, is the memory signature of a self-sustaining narrative.

**A correction to the usual diagnostic.** A zero lag-k conditional mutual information
I(X_{t+1}; X_{t−k} | X_t) for every k separately does **not** establish first-order Markov
dependence. The Markov property is I(X_{t+1}; X_{<t} | X_t) = 0 for the whole past jointly, and
pairwise zeros can coexist with joint dependence (an XOR-type interaction of two lags). Test
the joint quantity, with a permutation null that preserves X_t, and report the per-lag values
only as diagnostics.

**Formal layer.** Lean: the Chapman–Kolmogorov identity for finite stochastic matrices, the
Kemeny–Snell lumpability theorem (lumped chain Markov ⇔ row-sum condition), and that the odds
law implies first-order Markov log-odds with drift log ρ. Python: exact rational checks of
lumpability on the fitted chains; Hypothesis search for chains that pass Chapman–Kolmogorov
while failing order-1 tests, which bounds the test's power.

**Falsification commitment.** If, on corrected and author-disaggregated sequences, the minimal
order is 1, the Hawkes kernel is exponential with a branching ratio well below 1, and
log-odds increments are serially uncorrelated with zero drift, then the feedback-loop account of
Paper 0 is not supported at the measured timescale. E7 (common shock) becomes the default.

**Data requirement.** The current half-month stratified scrape is too sparse for these
methods, which need continuous streams. Collect full channel histories (Telegram) and dense
contiguous windows (Reddit) at a daily or finer resolution, pre-registered before outcome
inspection. GDELT is reachable through BigQuery; ACLED needs an API key.

### The joint model: a latent Gaussian copula for the six themes

**Why.** The six themes are correlated indicators of one predicted pattern, not six unrelated
outcomes. Paper 0 measured them in two ways, and both lose information. Marginal prevalences
throw away co-occurrence. The 64-cell configuration JSD keeps it, but was badly biased at
realistic sample sizes (Paper 0, Table 3: true 0.012, estimate 0.116). A copula separates the
two things the series needs: *how often* each theme occurs (the margins) and *how themes go
together* (the dependence).

**Identification caveat.** For binary outcomes, Sklar's theorem does not give a unique copula
(Genest and Nešlehová 2007), so a general copula on the observed 0/1 codes is not identified.
The series therefore uses a latent formulation. Each post i has a latent vector
Z_i ~ N(μ_{s(i), d(i)}, R), and theme t is present iff Z_it > 0. Here s is the side and d the
distance cell. R is a correlation matrix (unit diagonal, the probit scale normalization) of
tetrachoric correlations. This is the multivariate probit, a Gaussian copula with probit
margins. Under it, R is identified from pairwise co-occurrence.

**Estimands.**
1. *Primary (pre-registered):* the within-side distance effect on the signed composite of the
   latent means, c'(μ_{s,distant} − μ_{s,local}), with c = (−1, −1, +1, +1, −1, 0) over T1–T6.
   It is averaged over sides, and its interaction with side is reported. This is the single
   primary test of the multiplicity architecture.
2. *Guilt transfer:* Δρ = ρ_{T2,T4}(distant) − ρ_{T2,T4}(local) within each side. The article's
   central mechanism is blame of a leadership (T2) sliding into blame of a whole people (T4), as
   in the G2b card. That is a claim about dependence, not prevalence, and the copula is the only
   instrument in the series that measures it directly. R is allowed to vary by distance cell
   (R_d), with partial pooling toward a common R.
3. *Configuration divergence:* the 64-cell JSD between cells, computed from the fitted model
   rather than from raw cell counts. This removes the sparse-cell bias.

**Estimation.** Bayesian multivariate probit (Stan or PyMC), with an LKJ prior on R and
hierarchical priors on the side × distance effects (partial pooling across themes for the
secondary theme-level effects). Pairwise composite likelihood is the frequentist check. When
codes come from a classifier rather than humans, the validated emission layer (sensitivity and
specificity per stratum) sits between Z and the observed codes, as in Paper 0; with gold codes
it is absent.

**Bounds before assumptions.** When two themes are known only through separate samples, their
co-occurrence is bounded by the Fréchet–Hoeffding bounds,
max(0, p + q − 1) ≤ P(T_a ∧ T_b) ≤ min(p, q), with no copula assumed. Every co-occurrence
result is reported first against these bounds and then under the copula, so readers can see how
much the Gaussian dependence assumption contributes. This is the same ladder used for missing
locality, and Paper 8 treats it as a gluing problem: the margins are the local data, and the
copula is the extra assumption that glues them.

**Model checking and alternatives.**
- *Posterior predictive checks* on all 15 pairwise co-occurrence rates and on the three-way
  T2 ∧ T3 ∧ T4.
- *Tail dependence:* the Gaussian copula has none. If extreme posts carry T3 and T4 together
  more often than it predicts, fit a t-copula (symmetric tail dependence) or a vine (pair-copula)
  construction.
- *A discrete alternative:* a latent class model, which treats co-occurrence as a mixture of
  rhetorical "types" rather than correlated propensities. Model comparison by LOO.
- *Measurement invariance (Paper 1):* R is estimated separately by language (Arabic, Hebrew,
  English). If the dependence structure differs across languages, cross-language comparisons of
  dependence are withdrawn, not pooled.

**Sample size.** Tetrachoric correlations involving rare themes (T3 and T4 under 10%) are
imprecise. Paper 0's pilot (at most 60 coded posts per stratum) cannot support R. Before
fieldwork, a simulation power analysis sets the cell sizes: roughly 150 coded posts per
side × distance cell for the common themes, with pooling or oversampling of rare-theme posts
(two-phase weights, as in Paper 0) for any correlation involving T3 or T4.

**Verification.**
- *SymPy / Arb:* Sheppard's orthant formula P(Z_a > 0, Z_b > 0) = 1/4 + arcsin(ρ)/(2π) for
  zero thresholds, and the bivariate normal CDF for general thresholds against certified
  numerical integration.
- *Lean:* the Fréchet–Hoeffding bounds for two events, and their sharpness.
- *Hypothesis:* simulated data with a known R is recovered within its credible intervals.
  Coverage is measured as in Paper 0's coverage study.
- *Z3:* consistency of the bound ladder; every rung is contained in the one above.

**Where it is used.**
- Paper 1: R by language, as a measurement-invariance test.
- Paper 2: the primary composite test and guilt transfer.
- Paper 8: margins, gluing and the Fréchet ladder.
- Paper 9: a dynamic copula, R_t, so that memory in co-occurrence is measured alongside memory in
  prevalence.

**Falsification commitment.** If, within each side, ρ_{T2,T4} does not differ between distant and
local posters (the credible interval for Δρ includes 0 at the pre-registered sample size), the
claim that guilt transfer grows with distance is withdrawn. Any prevalence result stands or falls
separately.

### Target and act axes: separating the right to fight, conduct, and eliminationism

**Why.** A theme code such as T3 (valorization of violence) mixes three different things: support for armed
struggle against an armed organization, advocacy of destroying or expelling a people, and praise with no
object. Paper 0's exploratory run shows the mixture: of the seven T3 posts in one frame, two were armed
struggle against an organization, one was eliminationist, one was an ambiguous target with an act of
destruction, and three had no target at all. A rate that mixes them cannot be read as one thing.

**Instrument (codebook Section 6).** *Target*: G (a group as a whole), O (an armed organization or its
fighters), L (a government or leadership), N (none), A (an ambiguous place-name target). *Act*: A0 (none),
A1 (criticism or blame), A2 (support for defeat by force aimed at military objects), A3 (advocacy of
destruction, expulsion, killing, starvation or deprivation of persons because they belong to the target).
Derived flags: *eliminationist* = A3 and G; *armed struggle against an organization* = O and A2. An optional
token flag is coded as a binary field. The axes are applied to every side and every language by the same rules.

**Three questions kept apart.** The right to go to war (jus ad bellum), conduct in war (jus in bello), and
eliminationism are separate questions with separate evidence. The author's premise, **taken as given and not
tested here**, is that Israel had the right to go to war against Hamas after 7 October 2023. That premise
does not license any particular conduct and says nothing about the conduct of either party. The comparison
the paper draws is that eliminating a regime or an organization is not eliminating a people (Germany and
Japan after 1945, and reconstruction aid), which is a claim about aims, not about any one operation.

**The asymmetry premise and why it stays out of the instrument.** The author holds that Hamas's stated mission
is eliminationist, so that support for that mission cannot be non-eliminationist, and that this makes a
symmetric analysis a category error for that organization. That is an interpretive claim about an
organization's aims. If it were built into the codes, the instrument would return it (circularity), and
imputing an organization's mission to every supporter is the first element of the invariant the paper
criticizes. The series therefore tests it with data: a **Hamas-authored corpus** (the 1988 Charter and the
2017 document, read in full before any quotation, plus later statements by office-holders) and an
**official-statements corpus** for the claim that parts of the Israeli far right argue for more than state
policy aims. Both are coded on the same axes as everything else. If the premise holds, the data will show it
and the instrument was not rigged; if it fails in some respect, the series reports that.

**Exploratory pilot result (not pre-registered, language-model coders, counts only).** Agreement before
adjudication: target 73.8% (κ 0.60), act 90.5% (κ 0.82); the target axis is moderate and needs native-speaker
coders. The eliminationist flag was found in the right-wing Israeli Telegram frame (4 of 60 coded;
posterior mean 0.080, 95% [0.026, 0.167]) and r/Israel (2 of 60; 0.018 [0.001, 0.079]), once in Western
replies, and not in the Israeli news, Gaza-side news or r/Palestine frames (upper limits near 0.08). These
frames are not comparable samples of whole populations, and the Gaza-side frames contain no organization-authored text.
Details are in `ANALYSIS_target_act_israeli_side.md`.

**Use in the papers.** Paper 1: both axes in the validated codebook and the benchmark, with measurement
invariance by language. Paper 2: T3 is split by target before the primary composite; the copula is fitted on
the split themes, and *armed struggle against an organization* is not scored as a distance-effect signal.
Paper 6: coordination signatures are reported by target and act. Sequel S1: the same axes for two speakers.

**Falsification commitment.** If, after the split by target, the distance gradient in T3 is carried entirely
by the objectless and organization-directed posts and not by G-directed A3 posts, the paper's claim that
distance raises *delegitimization of a people* is withdrawn for T3, and only the organization-directed claim
remains.

### Tokens: exploitation versus aligned use

A token is a member of a group presented as evidence of the group's stance, or as a shield against a charge
of hostility to it (the "good Jew" and "bad Jew" dichotomy is one case; a Palestinian critic of Hamas and a
friend named in a disclaimer are others). Every side uses tokens, so the device is not a mark of one side.
What separates uses is a **relation**, not a property of a sentence: *selection* (was the person chosen, or
sampled), *representation* (do they speak for themselves or for the group), and *dissent* (does the
amplification survive disagreement). The aim behind a use also differs: an eliminationist aim denies a
people's claim to exist or to govern itself and offers the token as proof of consent; a self-determinative
aim accepts each people's claim and treats coexistence as the goal. The text alone shows only that a member
is cited, so the series makes no token claim from text. Paper 0 codes the optional flag; Paper 4 (survey
experiment) varies selection and dissent; Paper 6 reads the relation off account networks where available.
The Power and Power chapter [read in full, open access] supplies the distinction between being assimilated
and being an assimilationist (p. 112) and the "good Jew" as a strategy (p. 115); the series uses those two
descriptive ideas only.

### From measurement to attribution: actor-agnostic detection of external influence

The series first measures distortion (Papers 0–2) and then asks what causes it (Papers 3–6).
Attribution of influence to an outside actor is the last step and depends on the first: a
distortion that cannot be measured cannot be traced to a source. The attribution layer is built
around one rule: **the identity of the actor never selects the method.** The same estimand,
design and falsification criterion apply whether the candidate is Qatar, Iran, Russia, Israel,
a Western government, a diaspora organization or a domestic political group. A test that is run
on one candidate only is not part of the series.

*Four institutional questions, asked of every candidate actor:* who finances the activity; who
controls distribution; who benefits if the narrative moves; who bears the consequences if it is
wrong. The fourth question is the through-line (power separated from consequence) in its
institutional form.

*Covert and overt channels are separate objects.* Covert operations leave coordination
signatures (shared timing, shared content, account age, network structure) and, for a small
set, attribution by a platform or a government. Overt channels leave filings: FARA registrations,
Section 117 disclosures, public contracts. Paper 6 handles the first, Paper 5 the second. The
typology is fixed before data are examined, and a channel is never reclassified after results.

*Estimands are defined by interventions, not by correlations.* For an actor *a* and an outcome
(a theme share in a frame, or the credibility of local dissent), the estimand is the change in
the outcome if *a*'s activity were removed, holding the rest of the system fixed. Designs: event
studies around platform takedowns (the removal is the intervention); staggered
difference-in-differences around disclosed gifts and contracts; mediation through measured
variables (volume, timing, amplification) with sensitivity analysis. Each paper states which
estimand it identifies and which it does not.

*Controls that make the instrument testable.* **Positive controls:** operations whose
attribution a platform or government has published (for example the networks removed by Meta and
OpenAI in 2024, the operations tied to Iran by the Director of National Intelligence in July
2024, the Russian network named by France in November 2023). The detector must find them.
**Negative controls:** placebo actors with no plausible channel, placebo outcomes (themes the
theory does not link to the actor), and placebo dates. The detector must not find them.
Detection limits are reported: the smallest operation the design could have seen.

*What is not yet known, and must stay stated as such.* No published source measures a change in
belief caused by any of the listed operations; the two studies of earlier operations (Bail et
al. 2020; Eady et al. 2023) found no measurable attitude effects. Attribution of an operation
to an actor is not evidence of effect, and an effect on a feed is not an effect on belief. A
Paper 6 result is therefore worded at the level it identifies: coordination found, source
attributed or not, reach estimated, belief effect not estimated.

*Hypothesis H4 of Paper 0 (Section 9.3)* is the first statement of this rule: the same test
for any candidate actor, with the same falsification criterion.

*Companion output.* An industry-journal essay (*Who speaks for a population?*) carries the
institutional implications without the mathematics: the separation of power from consequence,
and three duties for intermediaries (do not lose information in transmission; do not exceed
the legitimate authority of your evidence; do not confuse the interests of the intermediary
with those of the population represented).

## 4. Data architecture (four layers, explicit joins)

| Layer | Unit | Examples | Joins to |
|---|---|---|---|
| Institutional | institution-year | Section 117, endowment, centres, branch campuses | Behavioural (institution), Informational (institution's subreddit) |
| Behavioural | event | protests, statements, encampments | Institutional (location), Informational (time window) |
| Informational | platform × time | volume, engagement, trending, takedowns | Semantic (aggregation) |
| Semantic | post / author | T1–T6 codes, stance, language | Informational (author, time) |

Every join is a declared map between unit categories. Paper 8 supplies the conditions under
which a join preserves the quantity being estimated, and Custodiet certificates record that
each join used in a paper satisfies them. An undeclared join is treated as an error, not a
convenience.

## 5. Cross-cutting standards (every paper)

- **Symmetric selection.** Every filter applied to one population is applied to all. "Non-extremist" is never a filter on one side only.
- **Pre-registration** of hypotheses, falsification criteria, and analysis code before outcome data is examined.
- **Measurement error.** Report raw apparent prevalence, the corrected value, an admissibility flag, and the share of bootstrap draws that are inadmissible. Never clip.
- **Language parity.** Native-speaker validation in Arabic (Levantine and Gulf) and Hebrew. Report machine-translation error as data (Paper 0 shows why).
- **Ethics.** AoIR 3.0 guidelines; hash author identifiers; redact private individuals; IRB for Paper 4; no redistribution of unlicensed text.
- **Anonymization (no-near-miss).** `docs/paper_standard/ANONYMIZATION_SOP.md` decides, for every exhibit, whether names, faces, handles and page names need masking (classification, identifiability tests, harm and context, decision table, flat opaque fills, verification, decision log). Both repositories are public, so third-party text and identifiers never enter them, encrypted or not.
- **Source access.** When the network allowlist blocks a source, the response is to request the host through the environment's approval card, never to skip the source and report that it was not read. A repository hook (`docs/paper_standard/blocked_host_hook.sh`) reminds the agent of this. A source the site itself refuses to serve is reported as not read until the text is supplied.
- **Verification battery** (CLAUDE.md, PAPER_STANDARD.md §7): Lean for formal claims; exact computation for every number; Hypothesis, Z3, and SymPy where applicable; N/A recorded with a reason.
- **Citation certification** (docs/paper_standard/CITATION_CERTIFICATION_PLAN.md): every empirical premise pinned to a source hash, a locus, and a reviewer judgment.
- **Adversarial collaboration.** At least one co-author or registered reviewer per paper whose priors on the conflict differ from the lead author's. Disagreements go into the paper.
- **Multiplicity architecture.** The themes are not six independent hypotheses. The theory predicts a signed signature: with distance from consequence, T3 and T4 rise, T1, T2 and T5 fall, and T6 is unsigned. Each paper therefore pre-registers **one primary test**: the within-side distance effect on the signed composite (estimated in the latent Gaussian copula model below, which respects their dependence). Theme-level effects are secondary. They are estimated in a hierarchical model with partial pooling across themes, and their signs are checked against the predicted signature. Bonferroni is reserved for genuinely separate hypotheses. The family and the direction of each test are fixed before coding, never after; Paper 0's pilot used a six-theme family and keeps it. Monte Carlo error is reported for every posterior probability compared with a threshold. Agreement of the six theme-level marginals with the joint model is a consistency check, and Paper 8 formalizes it as a gluing condition.
- **Platform parity.** Contrasts across platforms are labelled confounded unless matched. Single-platform contrasts are primary.

## 6. Sequencing and milestones

| Phase | Months | Deliverables |
|---|---|---|
| A | 0–3 | Paper 0 released; Paper 1 codebook and coder training; pre-registrations for Papers 2 and 4 |
| B | 3–9 | Paper 1 (measurement and benchmark release); Paper 8 formal core in Lean; Section 117 data assembled; continuous-stream collection and pre-registration for Paper 9 |
| C | 9–18 | Papers 2 and 4; Paper 5 pre-registration and pre-trend audit |
| D | 18–30 | Papers 3, 5, 6, 9 (continuous-stream collection for 9 begins in Phase B); Paper 7 archival work in parallel |
| E | 30–36 | Synthesis |

## 7. Open decisions (for the author)

1. Whether Paper 8 leads (foundations first) or follows Paper 2 (application first). Recommendation: write the formal core alongside Paper 2, so the theory answers a real data problem.
2. Whether Paper 4 needs Arabic-speaking samples in the region (higher cost, higher ethical burden) or is limited to Western and Israeli audiences.
3. Which outlets to target: political communication (*Political Communication*, *JOC*), methods (*Political Analysis*, *Sociological Methods & Research*), formal (*LICS*/*ACT* for Paper 8), history (*Irish Historical Studies*).
4. Access to the IsamasRed Reddit corpus (by request) and to a Section 117 extract (needs ed.gov hosts on the allowlist).
5. Which actor-agnostic positive controls are admitted: only operations attributed by a platform or a government in a public report, or also those attributed by independent researchers. Recommendation: the first set as primary, the second as a sensitivity analysis.
6. Whether the target and act axes enter the paper's own tables (needs regeneration of the generated numbers) or stay in the codebook and the analysis note until the next coding round.
7. The thread exhibit (G4–G7): keep the verbatim comments with names masked, or paraphrase them.
8. Primary texts still to read before they are quoted as anything but "taken as given": the Byrnes (1946) and Marshall (1947) speeches (need two hosts on the allowlist), and the Hamas documents for the asymmetry premise.
9. A data repository for the Zenodo package (only the author can create it), and a private vault with an age public key for the third-party text (task pending).
10. Native-speaker review of the Arabic and Hebrew renderings and of the target axis, before any number from the target and act axes is used substantively.
