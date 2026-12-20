# Epistemic Distance: a research series

**Draft metaplan · 20 December 2026 · Sam Leizerman, LIOR Research Initiative**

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

## 2. Competing explanations the series must discriminate

The design does not assume any one of these. Each paper is built to tell several of them
apart, and several may hold at once.

| ID | Explanation | Signature that would distinguish it |
|---|---|---|
| E1 | **Cost–distance asymmetry** (structural; no bad faith needed) | Gap grows with cost-distance at every platform, period, and funding level |
| E2 | **Algorithmic amplification** | Ranked-feed share exceeds organic share; the gap shrinks under chronological feeds |
| E3 | **False provenance / lemons** | Credibility of genuine local dissent falls after exposure to debunked clips |
| E4 | **Foreign institutional funding** | Discourse shifts after large gifts relative to matched institutions, through measurable mediators |
| E5 | **Coordinated influence operations** | Network and timing coordination signatures; attribution by platform takedowns |
| E6 | **Pre-existing ideological selection** | The gap is present before funding and before the war, and tracks pre-war institutional ideology |
| E7 | **Common shock** | Synchronized shifts across all units after geopolitical events, with no cross-sectional differences |
| E8 | **Identity entrepreneurship** (Orwell's transferred nationalism) | Gap concentrated in actors with domestic status returns; insensitive to local facts |

**Falsification commitments, recorded before data collection.** For each paper the
pre-registration states the result that would count *against* the motivating hypothesis.
Examples:
- Paper 2: if T4 prevalence is statistically indistinguishable across corpora once selection is symmetric, the "third corpus centred on delegitimization" claim is withdrawn.
- Paper 5: if pre-trends explain post-gift differences, E4 is not supported.

## 3. The papers

| # | Working title | Question | Primary methods | Data | Depends on |
|---|---|---|---|---|---|
| 0 | *Each Dollar a Bullet, Each View a Vote* (current draft) | Does a local/distant gap exist, and what shape is it? | Element-by-element exhibit analysis, two toy models (Lean-certified), descriptive quant with a benchmark | User screenshots; Reddit, Telegram; open datasets (wdj1995, GramGrin) | none |
| 1 | **Measuring delegitimization across languages** | Can T1–T6 be measured reliably in Arabic, Hebrew, and English? | Codebook; two blind human coders per language (κ ≥ 0.7); multilingual classifier; per-language sensitivity/specificity; Rogan–Gladen correction with admissibility; a released benchmark | Stratified multilingual sample, ≥ 600 items per language | 0 |
| 2 | **The distance gradient** | Does T3+T4 share rise with cost-distance from Gaza, within platform? | Matched-platform comparisons; multilevel models (post ⊂ author ⊂ community ⊂ platform ⊂ period); partial identification of unobservable populations via monotone (Kan-extension) bounds | Reddit (university, national, and topical subreddits), Telegram, open X corpora; time-stratified | 1, 8 |
| 3 | **Ranking as an amplifier** | Do ranked feeds amplify T4 relative to organic supply? Does this moderate the distance effect? | Sock-puppet audits with a chronological control; moderation (distance × exposure); test of the toy model's odds law | Audit accounts (platform terms permitting); public trending data | 1 |
| 4 | **A lemons market for dissent** | Does exposure to misdated or coerced dissent clips discount genuine ones? | Pre-registered survey experiment (US, UK, Israel; Arab samples where feasible); heterogeneity by perceived reprisal risk | Panel provider; IRB | 1 |
| 5 | **Gifts and gradients: foreign funding and campus discourse** | Do large foreign gifts (Qatar, Israel, others) predict changes in campus discourse, and through what? | Event study and staggered difference-in-differences; matching on endowment, rank, international share; distributed lags; mediation with Imai–Keele–Tingley sensitivity; moderated mediation IE(A) = α₁(β₂ + β₄A) | Section 117 disclosures (typed: research contract, gift, branch campus); university subreddits; protest counts (Crowd Counting Consortium); course and centre records | 1, 2 |
| 6 | **Coordinated narrative supply** | How much of the distant corpus is coordinated or inauthentic, and on whose behalf? | Coordination detection (co-timing, co-content, account age); network diffusion; matching against attributed takedown lists | Platform takedown disclosures (OpenAI/Meta reports, the goldenowl Iranian-IO list); open corpora | 1 |
| 7 | **The Troubles as a closed case** | How did the Irish-American gap open, persist, and convert to peace? | Historical process tracing; text-as-data on the Irish-American press (1969–98); NORAID filings (FARA), CAIN archives; event study around the 1981 hunger strikes, 1994 ceasefire, 1998 agreement | CAIN, PRONI, FARA, newspaper archives | 1 (codebook adapted) |
| 8 | **Gluing evidence: a categorical theory of admissible inference across observational units** | When may post-, author-, institution-, and event-level evidence be combined, and what bounds survive? | Kan extensions as monotone partial-identification bounds; sheaf gluing and its obstructions for multi-resolution data; string-diagram causal models (interventions as rewrites, mediation as factorization); Lean formalization | Synthetic plus the data from Papers 2 and 5 | Custodiet |
| S | Synthesis monograph or review | What drives epistemic distance, and what reduces it? | Meta-analysis across Papers 1–7 | All | All |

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
- **Verification battery** (CLAUDE.md, PAPER_STANDARD.md §7): Lean for formal claims; exact computation for every number; Hypothesis, Z3, and SymPy where applicable; N/A recorded with a reason.
- **Citation certification** (docs/paper_standard/CITATION_CERTIFICATION_PLAN.md): every empirical premise pinned to a source hash, a locus, and a reviewer judgment.
- **Adversarial collaboration.** At least one co-author or registered reviewer per paper whose priors on the conflict differ from the lead author's. Disagreements go into the paper.
- **Platform parity.** Contrasts across platforms are labelled confounded unless matched. Single-platform contrasts are primary.

## 6. Sequencing and milestones

| Phase | Months | Deliverables |
|---|---|---|
| A | 0–3 | Paper 0 released; Paper 1 codebook and coder training; pre-registrations for Papers 2 and 4 |
| B | 3–9 | Paper 1 (measurement and benchmark release); Paper 8 formal core in Lean; Section 117 data assembled |
| C | 9–18 | Papers 2 and 4; Paper 5 pre-registration and pre-trend audit |
| D | 18–30 | Papers 3, 5, 6; Paper 7 archival work in parallel |
| E | 30–36 | Synthesis |

## 7. Open decisions (for the author)

1. Whether Paper 8 leads (foundations first) or follows Paper 2 (application first). Recommendation: write the formal core alongside Paper 2, so the theory answers a real data problem.
2. Whether Paper 4 needs Arabic-speaking samples in the region (higher cost, higher ethical burden) or is limited to Western and Israeli audiences.
3. Which outlets to target: political communication (*Political Communication*, *JOC*), methods (*Political Analysis*, *Sociological Methods & Research*), formal (*LICS*/*ACT* for Paper 8), history (*Irish Historical Studies*).
4. Access to the IsamasRed Reddit corpus (by request) and to a Section 117 extract (needs ed.gov hosts on the allowlist).
