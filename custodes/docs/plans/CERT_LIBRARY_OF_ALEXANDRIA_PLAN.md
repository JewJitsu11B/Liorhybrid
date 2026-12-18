# Plan: the Cert Library of Alexandria, a certificate API for AI agents (rev. 3, 2026-12-16)

Name (Sam, 2026-12-16): **the Cert Library of Alexandria** is the whole v0.1.10 deliverable, the API
through which agents reach what is certified and the lemma certificates it keeps. Formerly "the certificate
API" (`CERT_API_PLAN.md`, rev. 2). The Lean library `Custodes`, called the certificate library in the
papers, is a different object and keeps its name. Code identifiers planned below (`custodes_cert.api`,
`custodiet api`) are unchanged until the code exists.

Requested by Sam, 2026-12-16: an interface through which an AI agent writing a paper or code can reach the
certificate library, so that it builds on what is already certified and catches its own errors early instead
of at the release gates. Nothing here is implemented. Status labels as in the other plans: everything below is
**future work** until a phase is merged and its checks have run.

Rev. 2 (Sam, 2026-12-16): decisions recorded in section 6. The index covers Mathlib and Physlib (PhysLean) as
well as the project's own library, and an outside lemma is never trusted: it is certified on first use and the
certificate kept (section 2d), so the library grows with use.

## 0. The problem, measured against how agents work today

An agent writing about, or code against, this library currently works from file reads and memory. The costly
failures in this project's own history were of exactly that kind:
- a number typed from memory that the self-test had long overtaken (README and SELFTEST.md said 11 and about
  750 while the self-test had 28 and 1,901; now caught by `tools/doc_stats.py`);
- a `\lean` tag cited in a paper with no satisfiability witness behind it (the G4 finding on the field
  manual's LP tags), discovered only when G4 ran on a copy of the paper;
- a certificate rejected by the kernel with `Tactic decide failed` and nothing more, leaving the agent to
  guess which row, which constraint, which field;
- the same claim re-derived several times because there was no lookup for "is this already certified, and
  under what statement".

Each was found eventually; each cost a full gate run or a battery to find. The API moves the finding to the
moment of writing, at the cost of milliseconds to seconds.

## 1. Settled facts the API must not break

1. **The gates stay the authority.** Nothing the API returns is a release verdict. A paper or library built
   with the API still passes G0 to G8; the API is the fast inner loop, the gates the outer one.
2. **The agent is an untrusted producer.** Every certificate an agent submits is checked exactly as one from
   any other producer: validate, re-check, Lean kernel. The API never takes an agent's word for anything.
3. **Trust labels never upgrade.** Every answer states how it is established: `kernel` (Lean kernel, this
   call or a recorded run), `kernel+replay` (also replayed by G3's two kernels at a named commit),
   `recheck` (an independent re-check only), `validated` (form only), `unchecked`. A cached answer says
   `REUSED` with its key, never `PASS` (the v0.1.8 speed-track rule).
4. **The registry changes only by reviewed diff.** The API can read the G4 registry and can write a
   *proposed* diff to a file; it cannot change the registry. Statement fingerprints remain the human
   checkpoint.
5. **Returned text is data.** Statements, notes and corpus sidecars come back as typed fields; nothing in a
   certificate or registry entry is ever an instruction to the agent.

## 2. What the API offers

One core module, `custodes_cert.api` (shipped package, stdlib plus the package's own dependencies), with
three front ends over the same functions: the Python API in process; `custodiet api <verb> --json` (the CLI
already prints one JSON record per command); and an MCP server, `custodiet-mcp` (stdio), so an agent such as
Claude Code calls it as tools. Every call returns one JSON object: `verdict`, `trust`, `data`, `errors`,
`provenance` (commit, toolchain pins, run id when reused), `seconds`.

### 2a. Find: what is already certified

| Verb | Returns |
| --- | --- |
| `search(query, kind?, family?)` | registry entries, spec ids and corpus certificates matching a keyword, a Lean name, a symbol or a spec id; lexical and symbol search over the registry's `statement`, `decl`, `module` and the corpus sidecars' source citations (no embeddings in phase 1) |
| `get(tag or decl or fingerprint)` | one entry: exact statement (pretty-printed by Lean), fingerprints (`expr_hash`, `deps_hash`, `pp_sha256`), axioms, satisfiability witness if any, trust label, scope note (the G8 text), the commit it was last checked at |
| `cite(tag, format)` | a ready citation: `\lean{tag}` for LaTeX, a Markdown code span with the fingerprint in a comment, or a Lean `import` plus the constant name; refuses a tag without a satisfiability witness when the statement has hypotheses (the "no empty truths" rule, applied before the paper is written, not after) |
| `decls(query)` | declarations of the compiled Custodes library (names and types), read from the lean4export file G3 already produces, for code writing: "is there already a lemma for this" |

### 2b. Build: produce a certificate without hand-writing it

| Verb | Returns |
| --- | --- |
| `specs()` | every spec id with its family, claim, Lean statement shape and status (released, merged, planned) |
| `schema(spec_id)` | a JSON Schema for the certificate's data, the meaning of every field, one bundled valid example and the planted corruptions the self-test applies to it |
| `produce(spec_id, problem)` | runs the family's untrusted producer (the LP solver, the equilibrium search, later the SAT solver) and returns a sealed certificate, labelled `unchecked`; the agent must still check it |
| `validate(cert)` | form only, milliseconds: schema, canonical rationals, shapes, seal; errors carry a JSON path (`data.A[2][1]: "0.5" is not a canonical rational; write "1/2"`) |
| `recheck(cert)` | the independent re-check (seconds), without reading the witness where the family allows; errors name the mathematical reason and the row or constraint (`row 2: (A x)_2 = 7 > b_2 = 6`) |
| `check(cert, timeout)` | the Lean kernel (seconds to minutes), in the sandbox (bubblewrap, v0.1.8 decision 3), resource-capped; returns the checked declaration and its axioms |

Fail-fast order is the point: `validate` catches most authoring errors in milliseconds, `recheck` most
mathematical ones in seconds, and the kernel is reached only by certificates that are already probably right.

**Kernel error localisation.** Today a rejected certificate says only that `decide` failed. Each Lean checker
is a conjunction of decidable conditions; the plan adds, per checker, a diagnostic twin that evaluates the
conjuncts separately by compiled evaluation and reports the first false one with its indices. The twin is
untrusted and diagnostic only: the verdict is still the kernel's `decide` on the real checker, and a G0 planted
case fails if the twin and the kernel ever disagree on a verdict.

### 2c. Write: check a draft against the library

| Verb | Returns |
| --- | --- |
| `lint(paper)` | for a `.tex` or `.md` draft: every `\lean` tag resolved (G4's resolver), unknown tags, fingerprint drift against the registry, tags without a satisfiability witness, and the self-test and corpus numbers the draft states compared with `tools/doc_stats.py`'s current values; a pre-flight of G4 in seconds, not a replacement |
| `propose(tags)` | a registry diff file for new or changed statements, for a person to review and apply |

### 2d. The Library's lemma certificates: Mathlib and Physlib certified on use

Mathlib and Physlib are already built for the self-test (Custodes requires Mathlib; the Physlib cross-check
in `physcheck/` requires Physlib), so the API indexes them with the project's library. Indexed is not trusted.
Zero trust applies to them as to everything else: the concern is not the libraries' authors but the
transmission (what was fetched, built and cached on this machine), and zero trust makes no exception for
reputation.

- **Index (cheap, all of it).** Names, types and modules of every declaration in the built environment, from a
  `lean --run` metaprogram over the imported modules (the G2 and G4 metaprograms are the model). Each entry is
  labelled `indexed`: found, not checked.
- **Certify on first use (one and done).** When an agent cites or builds on an outside lemma, the API replays
  its full dependency closure in both kernels (G3's machinery: the reference kernel in a fresh process and
  nanoda), records its statement fingerprint, the `#print axioms` result and the pins it was checked under
  (Lean toolchain, the Mathlib or Physlib commit from `lake-manifest.json`, the hash of the exported closure),
  and stores a lemma certificate signed with the battery key. The entry's label becomes `kernel+replay`.
- **Reuse.** Later uses read the certificate instead of replaying, as long as every pin and hash in its key
  still matches; a changed byte anywhere in the closure, a moved manifest commit or a new toolchain voids it and
  the next use certifies again. Reuse is shown as `REUSED`, with the key.
- **Growth.** The library is the set of lemmas actually used, each certified once: it grows as papers and code
  reach for new lemmas, and the cost of checking a lemma is paid at most once per pin set.
- **Planted faults.** A lemma certificate reused after its closure changed; one whose export was altered after
  elaboration (the v0.1.8 attack A01, here applied to an outside library); a certificate signed with an unknown
  key; an `indexed` entry presented as `kernel+replay`.

Open point for Sam (section 6, item 5): how release runs treat these certificates.

### 2e. Compose (after the composition rules exist)

`compose(inputs, step)`: a later certificate that consumes earlier ones by fingerprint, enforcing the four
rules of the composition plan (`V0.2_PLAN.md`): scope never widens, assumptions accumulate, trust is the weakest
link, provenance is transitive. Until that design decision is made the API only reports, for any entry, what
it rests on (axioms, cited results, re-check-only parts).

## 3. Planted faults (G0 cases and API contract tests)

Each must be refused, or reported, for the named reason:
- a forged certificate (re-sealed, false claim) reported by `check` as anything but REJECT;
- a `recheck`-only answer labelled `kernel` (trust upgrade);
- a cached answer labelled `PASS` instead of `REUSED`, or reused after an input changed (key collision);
- `get` serving a stale fingerprint after the statement changed;
- `cite` issuing a tag for a hypothesis-bearing statement with no satisfiability witness;
- a diagnostic twin that names a conjunct the kernel did not fail on, or passes what the kernel rejects;
- error localisation pointing at the wrong cell (a planted single-cell fault must be reported at that cell);
- a certificate note containing instruction-like text returned other than as an inert string field;
- a `check` that writes outside its sandbox, or runs past its time cap.

## 4. Measuring "less time wasted"

The claim needs a number, not an impression. A fixed task set (write the LP certificate for a stated problem;
cite the torus obstruction correctly in a paragraph; fix a certificate rejected for one wrong cell; find
whether a stated lemma already exists) run by an agent with and without the API, recording: tool calls and
wall time to a kernel-accepted result, errors first caught by `validate` and `recheck` versus by the kernel or
a gate, and wrong citations that reached a draft. Reported as counts on the stated task set only, not as a
general speed-up.

## 5. Phases

1. **Core and CLI, read and check (S to M, 2 days).** `custodes_cert.api`: `search`, `get`, `specs`, `schema`,
   `validate`, `recheck`, `check`, structured errors with JSON paths; `custodiet api` verbs; contract tests;
   the G0 cases above that apply. Builds on `run.py`, `schema.py`, `specs.py`, the registry and the corpus.
2. **MCP server and sandbox (M, 2 days).** `custodiet-mcp` over phase 1; `check` inside bubblewrap with
   caps; `REUSED` caching keyed on content and pins; receipts signed with the battery key once v0.1.8
   mechanism 3 lands.
3. **Authoring aids (M, 2 to 3 days).** `cite`, `lint`, `propose`, `produce` for F1 and F2, `decls`; the
   diagnostic twins for the F1 and F2 checkers first.
3b. **The Library's lemma certificates (M, 2 to 3 days).** The index of the project's library, Mathlib and Physlib;
   certify on first use through G3's replay; signed lemma certificates and their reuse key; the planted faults of
   section 2d.
4. **Measurement (S, 1 day plus runs).** The task set of section 4, before and after.
5. **Composition (after the V0.2 composition decision).** `compose` and the dependency report.

## 6. Decisions (Sam, 2026-12-16)

1. **Placement: v0.1.10, after v0.1.9 (semiotics corpora).** Order: v0.1.8 hardening, v0.1.9 semiotics,
   v0.1.10 API. Its prerequisites are v0.1.8's sandbox and receipts; Sam chose to keep semiotics at v0.1.9
   rather than renumber it, so the API follows it.
2. **Front ends: CLI and MCP together.** The MCP server is a thin wrapper over the same core.
3. **Index scope: the project's library, Mathlib and Physlib**, every declaration indexed, each outside lemma
   certified on first use and kept (section 2d). The framework does not trust Mathlib or Physlib; it checks them.
4. **Local only for now.** The users are individuals; a server can come later and would be planned then.

## 7. Open for Sam

5. **Release runs and lemma certificates.** The v0.1.8 speed track says reused verdicts never count in a release
   run, and G3 already replays every closure in a release (about 31 minutes on 16 December 2026). Options:
   (a) keep that rule: lemma certificates save time while writing and in ordinary batteries, a release replays
   everything; (b) a release may reuse lemma certificates signed with the release key under identical pins,
   which saves the replay but makes the release depend on the key and on the reuse key's completeness;
   (c) a release replays only lemmas whose certificates are older than a set age or were signed by the battery
   key. Proposal: (a) until the attack catalogue covers reuse, then reconsider (b).
Held-out coverage (2026-12-18): lemma certificates for exact Bayes and conditional independence, DAG acyclicity, stationary distributions of finite Markov chains, collider bias and the bias-variance identity, from `HELDOUT_MATH_INVENTORY.md`; generic statements only.
