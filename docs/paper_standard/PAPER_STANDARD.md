# Paper standard: formal mathematical writing, verification and audit

This is the hard-coded standard for every mathematics/physics paper in this repository.
Use `template.tex` (same folder) as the starting file. A paper is not finished until every
box in §9 (pre-release checklist) is ticked.

Target reader: a professional mathematician (category theory, compositional game theory,
mathematical physics) who will reject ambiguity. Model layout: Ghani–Hedges–Winschel–Zahn,
*Compositional game theory* (LICS 2018) and similar LICS/CALCO papers.

---

## 1. Front matter (required)

| Field | Value |
|---|---|
| Title | States the object studied, not a slogan |
| Author | Sam Leizerman |
| Affiliation | LIOR Research Initiative (or as specified per paper) |
| Email | samleizerman@outlook.com |
| ORCID | 0009-0000-0133-2291 |
| Date / status | "Draft, ‹date›" until released; version note if it supersedes an earlier version |
| PDF metadata | title and author set |

**Abstract** (one paragraph, no citations, no undefined terms). Sentence by sentence:
1. Setting: the given data, with types ("Let X be a finite set …").
2. The central definition, stated in one sentence.
3. The main results, each in a clause, phrased so a reader can tell what is proved.
4. Instances/applications.
5. How the results are verified (Lean 4 / computation / proof in text).

## 2. Section structure (in this order)

1. **Introduction**: motivation (short, neutral); **Contributions** (bullets, each pointing to a numbered result); **Structure of the paper** (one paragraph); **Status of statements** (the tag legend from §5).
2. **Core definitions** (the section the reader checks first): data → definitions → examples right after each definition → first lemmas with proofs.
3. **Development sections**: one topic per section; each opens by fixing its notation.
4. **Conclusions and further work**: what is proved; what is assumed; **open questions**, each one well-posed (it names its objects and morphisms, is not trivially true or false, and is not already answered in the paper).
5. **References**: IEEE numeric style (`\bibliographystyle{IEEEtran}` with `\usepackage{cite}` and a `.bib` file; start from `references.bib`).
   - Citations are numbers in square brackets, [1], [2], …, numbered in order of first citation. The list is printed in that order, not alphabetically.
   - Several sources: [8], [9]; a range: [1]–[3]. A pinpoint goes inside the bracket: [5, Ch. I, Sec. 4], [2, p. 45].
   - A number is not a noun on its own: write "Lawson and Michelsohn [5] use…", not "[5] uses…".
   - Entry form, journal article: initials and surname for every author ("and" before the last); "Title in sentence case," *Journal Abbrev.*, vol. x, no. y, pp. a–b, Year, doi: ….
   - Conference paper: …, "Title," in *Proc. Name of Conference (ACRONYM)*, City, Country, Year, pp. a–b, doi: ….
   - Book: Author, *Title in Title Case*, ed. (Series, vol. n). City, State/Country: Publisher, Year.
   - Add a DOI wherever one exists. Abbreviate journal names as IEEE does (Invent. Math., Z. Phys., Amer. Econ. Rev.).
   - Run `check_refs.py` on the `.bib` and `.tex` files. It must report FAIL 0: every cited key exists, every entry has its type's required fields, and it prints the numbering in order of first citation.
   - Every paper has a `.bib` file, whatever builds the PDF. A paper not built by LaTeX (e.g. reportlab) keeps its
     `references.bib` next to the source, in printed order, and a checker confirms the two agree: same number of entries,
     same order, matching year, DOI and title, citations [n] first appearing in the order 1, 2, 3, …, and every entry
     cited. For the n-lemmas paper this is `tools/check_bib.py`; it must report FAIL 0, and `check_refs.py` must report
     FAIL 0 on the `.bib`. Adding, removing or reordering a reference changes the `.bib` and the printed list together.
6. **Appendix A: Formalisation and computation**: the protocol, a file table (theorems in file / theorems printed / result), the Lean ↔ text index map, and a "Not formalised" list.
7. **Explainer boxes** (optional, encouraged): shaded boxes headed *In plain words: ‹topic›* placed right after the result they explain, labelled "informal; no claims". They connect the result to other fields (economics, computing, physics, chemistry, biology), and every analogy in them must be accurate (check facts and numbers as in §6). They never introduce a new claim, and the status legend says so.
8. **Appendix B: Informal summary** (optional). Label it "makes no claims beyond the body". All informal, political or ELI15 material goes here or in the Introduction, never inside a definition or result.

## 3. Definitions checklist (D1): every definition must pass all of these

- [ ] **Every parameter in the defined name is used in the defining condition.**
  - Counterexample that was rejected: "(X, D, σ) is an *n*-lemma iff D is not achievable and every D∖{i} is achievable". Here *n* is only a label.
  - Correct form: "Let n ≥ 2. (X, K, σ) is an *n*-lemma if (i) |K| = n; (ii) …; (iii) …".
- [ ] Every variable is introduced with its type/domain ("Let X, K be finite sets and σ : X → 2^K").
- [ ] Quantifiers are explicit ("for some x ∈ X", "for every i ∈ K").
- [ ] Degenerate cases are excluded or handled: n = 0, n = 1, empty sets, X = ∅.
- [ ] No circularity; nothing is used before it is defined.
- [ ] Words like "equivalently", "i.e." and "in other words" introduce **only** something proved. Otherwise, make it a Lemma with a proof.
- [ ] Every hidden dependency is shown in the notation (write σ_u, not σ, when σ depends on u).
- [ ] Ambiguous adjectives are defined. For example, "symmetric payoff" must say whether u(x,y) = u(y,x) is meant or "the column player receives u(y,x)".
- [ ] The **problem** is stated: what is given, and what is sought ("decide whether K ∈ F_σ").
- [ ] For each definition, the Lean counterpart has the same parameters, e.g. `IsNLemmaOf (n : ℕ) σ := 2 ≤ n ∧ card D = n ∧ …`.

## 4. Notation (D2)

- [ ] **One symbol, one meaning** across the whole paper, figures included. Keep a notation table while writing.
- [ ] Never reuse: set names as element names (D = democracy vs D = desiderata), Σ as both a set and a summation sign, P as both a power set and a move, δ as both a deficit and the Kronecker delta (write [i = j]), n as both a cardinality and a player count (use m for players).
- [ ] Every symbol is defined before first use, including in captions and tables.
- [ ] Index conventions are fixed once (1-based in the text) and the Lean ↔ text map is given in Appendix A.
- [ ] Composition order is stated (";" means left to right: (a;b)(x) = b(a(x))).
- [ ] Group actions are written out, with left/right convention and matrix convention ((P_π)_{π(j),j} = 1).
- [ ] Only standard terms are used; anything else is defined first. No undefined jargon ("guard", "budget", "token", "banner").
- [ ] Glyphs: no characters outside the Basic Multilingual Plane (𝟙, 𝐀, 𝒫, 𝒥) in reportlab builds. Use (1,1,1), **A**, 2^K, J. Check `pdftotext` output for garbage (ᵽ, □).

## 5. Claim status (D3) and fidelity (D4)

Every mathematical assertion is one of:

| Kind | Requirement |
|---|---|
| Definition | §3 checklist |
| Lemma / Proposition / Theorem / Corollary | proof in text **or** a status tag |
| Example | a concrete instance of a numbered definition |
| Remark | interpretation only; adds no mathematical claim beyond what it cites |
| Conjecture / Open question | well-posed (see §2.4) |

Status tags, written after the statement:

- `[Lean: decl_name]`: the statement **as written** is the type-checked theorem. Same hypotheses, same generality, same quantifiers. If Lean proves less, say exactly what it proves ("arithmetic step only", "m = 2 only", "total maps only").
- `[Computation: script.py]`: exhaustive enumeration or exact symbolic (sympy) computation. Name the search bound ("words of length ≤ 6", "m ≤ 7").
- `[numerical: script.py]`: sampling or floating point; this is evidence, not proof. State exact results exactly (7/8, not 88%; "meets Δ² only at e₁, e₂, e₃", not "100% of samples").
- Untagged result → the proof follows in the text, ending with ∎.

Rules:
- [ ] Never write "everything is type-checked". List what is.
- [ ] Mark statements that hold by construction ("Proposition 5.5 is close to tautological: the rules were written so that it holds").
- [ ] Mark encoding-dependent results as such.
- [ ] State asymptotic claims with their hypotheses and as limits (lim_{t→∞}, needs ∫Γ dt = ∞).
- [ ] Probability statements state their independence or correlation assumptions.
- [ ] Equilibria say whether they are pure or mixed.
- [ ] Do not present slogans or metaphors as results ("politics is one-way"). Move them to Remarks or the informal appendix.
- [ ] When a cited textbook uses another sign or convention (e.g. Lawson–Michelsohn Clifford signs), say so.

## 6. Correctness (D5)

- [ ] Every formula, number, group order, dimension and threshold is re-derived independently (by hand or with sympy).
- [ ] Every "iff" proof has both directions.
- [ ] Every claim that a group acts on X checks that an action actually exists (equivariance). Matching dimensions alone are not enough.
- [ ] Representation claims name the group (SU(3) vs U(3) differ: 3̄ ⊗ det).
- [ ] Every enumerated list of maximal or extremal elements is checked to be complete.

## 7. Verification protocol (type-check protocol)

**Lean 4**
- Toolchain: Lean v4.35.0 + Mathlib, run from `canonicalization/lean`:
  `PATH=$HOME/.elan/bin:$PATH lake env lean <file>`.
- Forbidden: `sorry`, `admit`, `native_decide`, new `axiom` declarations.
- Every cited declaration has `#print axioms`, and the output is a subset of {propext, Classical.choice, Quot.sound}.
- `decide` on finite types: use `abbrev T := Fin k`, not `inductive … deriving Fintype` (the latter produced `sorryAx`).
- Clean up linter warnings (`omit [Fintype X] in`, deprecated tactics).
- Report the counts as "N theorems in file; k printed". Never call k/k "all theorems" unless k = N.

**Python**
- An independent second method for each Lean result where feasible, and the only method for counts (monoid sizes, 𝒥-classes).
- Every script prints `PASS=… FAIL=…` and exits cleanly. Exact arithmetic (Fraction/sympy) where claims are exact.
- Re-run copies in a scratch folder so the originals' output files are not overwritten.

**The standard salvo.** Every proof and every script passes all of these tools wherever they apply. When a tool does not
apply, say so in Appendix A ("no numpy arrays", "no PhysLean counterpart"); never skip it silently.

| Tool | Verification responsibility | Applies to |
|---|---|---|
| mypy | Static type consistency | every Python script |
| Pyright | Independent static type analysis | every Python script |
| beartype | Runtime type enforcement | every Python script |
| jaxtyping | Tensor shapes and numerical dtypes | every function taking or returning numpy/torch arrays |
| SymPy | Exact symbolic algebra and identities | every exact identity, eigenvalue, group order, dimension |
| Lean 4 + Mathlib + PhysLean | Machine-checked proofs; formalised physics | every formal claim; PhysLean for every physics claim it has a counterpart for |

The salvo covers three kinds of validity. Computational validity: code, types and runtime behaviour (mypy, Pyright,
beartype, jaxtyping). Mathematical validity: formal derivations and identities (Lean + Mathlib, SymPy). Physical validity:
consistency with established physics (PhysLean, plus the §6 representation checks).

How to run it:
- mypy: `mypy --ignore-missing-imports --follow-imports=silent <file>`; Pyright: `pyright <file>`. Both report 0 errors.
  Scope them to the paper's files, so errors in imported repository code are not counted against the paper.
- Annotate every function's parameters and return type, so beartype has something to enforce. No blanket
  `# type: ignore`, no `Any` escape hatches. A targeted ignore names its error code and gives its reason in a comment,
  and every one is listed in the release notes.
- beartype: run each script through `tools/bt_run.py` (see `docs/paper/nlemmas/tools/`). It imports the script through
  `beartype.claw`, so every annotation is checked on every call. A script with an `if __name__ == "__main__":` guard
  exposes `main()`. Before trusting the runner, check that it rejects a deliberately wrong type.
- jaxtyping: annotate shapes and dtypes (`Float[np.ndarray, "3 3"]`); they are enforced through the same beartype hook.
- Adding types must not change what a script computes. Save each script's output before typing; afterwards the plain
  output and the beartype output are both byte-identical to that baseline. Generated files (certificates, Lean files
  written by a generator) are byte-identical too, or are re-checked.
- Random sampling uses a private generator (`random.Random(seed)`, `np.random.default_rng(seed)`), never the global
  one: beartype samples from the global generator, which would otherwise shift the runs.
- PhysLean: for each physics claim (light cone, Lorentz group, Pauli, Gell-Mann or gamma matrices, gauge groups, the Lie
  bracket convention), check whether PhysLean has the matching definition. If it does, a bridge theorem proves the paper's
  object or statement agrees with PhysLean's, under the same rules as other Lean files. A convention mismatch (signature,
  normalisation, sign) is a finding and is reported precisely, with both conventions.

**Falsification and certified numerics.** The standard salvo checks that code and proofs are well-formed; these tools try
to break the claims and to certify the numbers. Run each one wherever its trigger applies, and record in Appendix A
which claims it covered and, for a tool that does not apply, why.

| Tool | Gap addressed | Trigger in a paper |
|---|---|---|
| Z3 | Satisfiability, logical consistency, countermodels | every finite existence or non-existence claim, every claimed obstruction or impossibility, every conjecture (search for small countermodels) |
| Hypothesis | Property-based testing, automatic counterexample search | every claim quantified over a family (all n, all set systems, all runs, all matrices of a kind) |
| python-flint / Arb | Rigorous numerics with certified error bounds | every number or inequality obtained in floating point that the text states as a value or a sign |
| SageMath | Independent algebra, group theory, topology, number theory | every group order, representation decomposition, homology group, invariant or count (as a second implementation) |
| Cadabra | Tensor algebra, index symmetries, field-theoretic identities | every identity with tensor indices or declared index symmetries |
| Pint | Physical units, dimensional homogeneity | every formula with physical dimensions |
| CrossHair | Symbolic execution, contract checking | helper functions with stated pre/postconditions in the check scripts |
| mutmut | Mutation testing: do the checks detect errors? | every check script: a check that still passes after its computation is mutated is vacuous |

How to install and run them:
- `pip install z3-solver hypothesis python-flint mutmut` (versions used for the n-lemmas paper: z3 5.5, Hypothesis 6.173,
  python-flint 0.9).
- SageMath (with GAP) from conda-forge: install Miniforge from its GitHub release, then
  `/opt/miniforge/bin/mamba create -y -n sage -c conda-forge sage python=3.12` (SageMath 10.10). Run scripts with the
  environment's bin directory first on PATH, `PATH=/opt/miniforge/envs/sage/bin:$PATH sage <script>.py`; without it Sage
  cannot find GAP.
- Scripts live in `<paper>/falsify/<tool>/` (z3, hypothesis, arb, sage). Each prints `PASS n / FAIL m`, exits 0 iff
  FAIL 0, and passes the standard salvo like every other script.
- Mutation testing writes mutants into the code, so it runs on a scratch copy of the paper directory, never on the
  repository while other work is in progress.

What each result may support (§5 tags):
- Z3 over a finite domain with the bound named (UNSAT, or a SAT model checked independently) supports `[Computation: …]`.
  Over an unbounded domain it is a search and supports only "no countermodel found up to …". Lean stays the authority for
  `[Lean: …]`; a Z3 result never replaces a Lean proof.
- Hypothesis is sampling. It supports `[numerical: …]` at most, never `[Computation: …]`. Every counterexample it finds
  is kept as a regression test (`@example`). Its value is falsification: a failing example is a finding.
- Arb ball arithmetic in which every step is certified supports `[Computation: …]` for the enclosed value. High-precision
  floating point (mpmath, numpy float128) is not certification and stays `[numerical: …]`. Monte Carlo estimates stay
  numerical, whatever the precision.
- SageMath, Cadabra and Pint results are second implementations: they confirm a value computed elsewhere, and a
  disagreement is a blocking finding until resolved.
- mutmut reports a mutation score per script. Every surviving mutant is either killed by a new check or justified
  (an equivalent mutant) in the release notes.

**Figures**
- Generated from the same formulas as the text. Axis labels and titles use the paper's notation.
- Captions define every symbol, say pure vs mixed, and label grid/sample estimates as estimates.

## 8. Peer-audit protocol (teams of three)

Run before every release. Split the paper into scopes (definitions; each development section; games/appendix; whole-paper structure). For each scope:

1. **Auditor A** audits against D1–D6 (§3–§6). Output: findings with location, check id, severity (blocking / major / minor) and exact replacement text. No edits; under 700 words.
2. **Auditor B** does the same audit blind, without seeing A's report.
3. **Adjudicator C** verifies each finding of A and B against the source files and Lean statements (not docstrings). C marks each finding CONFIRMED, REJECTED (with the reason) or MERGED, resolves conflicts, and outputs a final ranked fix list with exact text.
4. The author applies every confirmed BLOCKING and MAJOR item, re-runs §7, and rebuilds.
5. A **final audit** checks cross-references, tag fidelity and that every adjudicated item is resolved.

Audits report rigor and correctness only, never copy-editing or style advice.

## 9. Pre-release checklist

- [ ] Front matter complete (§1), including the ORCID and PDF metadata.
- [ ] Section order as in §2; the Introduction has Contributions + Structure + Status legend.
- [ ] Every definition passes §3. In particular, every parameter in a name is used.
- [ ] Notation table consistent (§4); text layer free of glyph garbage.
- [ ] Every result tagged or proved (§5); no overclaims.
- [ ] All numbers re-derived (§6).
- [ ] All Lean files re-run clean; axiom sets standard; counts reported honestly (§7).
- [ ] All Python checks re-run: PASS = total, FAIL = 0.
- [ ] Falsification and certified numerics (§7): Z3, Hypothesis, Arb, SageMath, Cadabra, Pint, CrossHair and mutmut run wherever their trigger applies; findings resolved; non-applicable tools recorded with the reason (a tool counts as not applicable only after the paper was searched for its trigger; one that was not run is never listed as a verification). Install missing tools and run them without waiting to be asked. `docs/paper_standard/verify_gate.py` checks this mechanically (a Stop hook runs it): a current `verify_stamp.json` from a full `tools/run_all.py` pass, `falsify/<tool>/` for each falsification tool or a `falsify/NOT_APPLICABLE.md` reason, and `falsify/mutmut/RESULTS.md`.
- [ ] The standard salvo (§7) passes: mypy and Pyright 0 errors; every script clean under beartype; jaxtyping on all array code; SymPy for exact identities; PhysLean bridge for every physics claim it covers, or "no counterpart" recorded.
- [ ] Peer audit and final audit done (§8); every confirmed item applied.
- [ ] Cross-references, figure and table numbers sequential and correct.
- [ ] Citations in IEEE numeric form (§2 item 5): a `.bib` file exists; `check_refs.py` reports FAIL 0 on it; for non-LaTeX builds the `.bib`-vs-printed-list checker reports FAIL 0; numbers follow order of first citation; every printed entry is cited in the text.
- [ ] No process language ("the agent found"), no temporary paths (/tmp/…), no model identifiers, no "For ‹person›" headings.
- [ ] Explainer boxes labelled informal, placed after the result they explain, analogies fact-checked.
- [ ] Politics, motivation and ELI15 material confined to the Introduction or the informal appendix. Empirical premises stated as "taken as given".
