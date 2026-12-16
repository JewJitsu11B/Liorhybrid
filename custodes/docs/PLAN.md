# Operation *Custodiet Ipsos Custodes*

Plan for a verification stack and SOP: Python performs computations; a scientifically significant
result is accepted only when a Lean kernel has checked it against a formal specification, under
listed assumptions. Every guard in the pipeline is itself tested against planted violations.

Status: plan, v0. Feasibility test of the core mechanism: done (Appendix A).

---

## 0. Principle

1. **Python's important results should not require trusting Python.** Python, SymPy, Arb and FLINT are
   untrusted certificate producers.
2. **Fail closed.** Every error, timeout, missing file, parse failure or unexpected kernel message is
   REJECT. A result never moves from certified to uncertified without being visibly marked as such.
3. **Every guard has a guard.** Each gate in §3 has a fixture suite of known-bad inputs. CI must go red on
   every fixture. A gate that has never been seen failing has not been tested.
4. **Bootstrap first.** Phase 0 applies the SOP to the existing 413-theorem corpus before any new
   machinery is built.

The trusted computing base (TCB), stated in full, is the target state:

| Trusted | Why it cannot be removed | Mitigation |
|---|---|---|
| Lean 4 kernel (v4.35.0) | it checks the proof terms | replay of every closure by `leanchecker` and by the independent kernel nanoda (G3); both read the same lean4export output, so the exporter is shared |
| Axioms `propext`, `Classical.choice`, `Quot.sound` | Mathlib's foundations | automated axiom audit (G2) |
| The *statement* of each cited theorem/specification | no checker can establish that a statement means what the paper says | statement registry and drift detection (G4); adjudicator reads Lean statements (PAPER_STANDARD §8) |
| The physical model | mathematics cannot verify a model against nature | assumption ledger (§2.6) |

**Not** in the TCB: Python, SymPy, FLINT/Arb, JSON tooling, the Lean→C compiler (because of kernel-mode
checking, §2.2), and the certificate generator (because data is bound by construction, §2.1).

---

## 1. What the repo has now (inventory, 2026-12-13)

| Item | State | Gap |
|---|---|---|
| `canonicalization/lean` | 413 theorem/lemma declarations, 336 `#print axioms` lines | axiom audit is hand-written per declaration; nothing enforces N = k |
| `lakefile.toml` | Physlib `rev = "master"` | the manifest pins a commit, but `lake update` drifts silently. Pin the SHA in the lakefile |
| `lean4/ProofHierarchy.lean` | ≥ 9 uses of `native_decide`; not in any Lake library, so never built | breaks PAPER_STANDARD §7; invisible to any check |
| Python checks | 10 top-level scripts print PASS/FAIL; `threeway/B2_mutation.py` is a mutation test | no runner, no exit-code gate; SymPy results are **differential evidence (L2)**, not certification |
| CI | `markdown-to-pdf.yml`, a disabled `rust.yml` | no Lean build, no axiom audit, no Python gate |
| Tooling installed | `python-flint 0.9.0` (includes Arb), `hypothesis`, `jaxtyping`, `Pint`, `sympy`, `mpmath` | none wired to Lean |

---

## 2. Design decisions (changes to the original proposal)

### 2.1 Bind data by construction; hashes are only provenance
Do not have Lean read the data file at elaboration time: `IO` during elaboration is not kernel-checked.
Instead, the **generator emits a `.lean` file whose theorem statement contains the data as literals**:

```lean
theorem cert_7f3a… : A.mulVec x = b        -- A, b, x defined as literal ℚ matrices above
  := checkSol_sound _ _ _ (by decide +kernel)
```

The kernel checks exactly the stated proposition about exactly those numbers. The generator can then
only produce a *wrong statement*, not a wrong acceptance. Two guards close that:
- **round-trip**: Lean prints the literals back in canonical form, and an independent parser byte-compares
  them with the canonical input file;
- **shape of statement**: the statement is one of a few fixed templates (`spec_id` + version); the template
  text is in the statement registry (G4).

SHA-256 of the canonical bytes, the git SHA, the `lake-manifest.json` hash and the Python lock hash go into
the provenance record. They identify the run; they do not establish correctness.

### 2.2 Kernel-mode checkers are the default; compiled checkers are labelled
`decide +kernel` evaluates the checker inside the kernel and adds **no axioms** (verified, Appendix A).
`native_decide` / `#eval` / a compiled binary trusts the Lean compiler and the C toolchain (and introduces
`Lean.ofReduceBool`). The rule:
- **L4 (Result certified)** requires a kernel-checked proof, with axioms ⊆ {propext, Classical.choice, Quot.sound}.
- A compiled checker may be used to triage quickly; its verdict is labelled `L4-compiled`. It never stands in
  for L4 in a paper.

This also settles most of "source code → machine code": in kernel mode no compiled code is trusted.

### 2.3 Floats are exact dyadic rationals
Every IEEE-754 double is exactly `m · 2^e`. Serialize floats as integer pairs (`{"m": "-6004799503160661", "e": -52}`),
never as decimal text. **JSON numbers are forbidden in the data contract.** All numbers are strings:
integers in decimal, rationals as reduced `"p/q"` with `q > 0`. Then no information is lost between Python
and Lean. The remaining gap concerns the *operations* (rounding error), which §2.4 handles.

### 2.4 Numerical tools are hint producers; Lean rechecks over ℚ
Gappa emits Rocq proofs and FPTaylor emits HOL Light certificates. Neither lands in Lean, and adopting
Rocq/Flocq would be the second proof assistant the proposal rightly wants to avoid. Use them, and Arb, as
**untrusted bound generators**. The certificate is a rational interval enclosure, which a Lean checker with a
soundness theorem rechecks. Concretely:
- Lean: `RatInterval`, operations on it, and `encloses_sound : x ∈ I → y ∈ J → x ∘ y ∈ I ⊙ J`, proven once.
- Python: Arb ball → dyadic endpoints (exact, §2.3) → certificate.
- Transcendentals: only after a Lean enclosure lemma exists for each function (from Mathlib's bounds,
  e.g. Taylor remainders for `Real.exp`). Check what Mathlib provides before scheduling this.

### 2.5 Assurance levels map onto the existing claim tags
| Level | Meaning | PAPER_STANDARD tag |
|---|---|---|
| L0 | unverified | (not allowed for results) |
| L1 | types, contracts, units (Pint), shapes (jaxtyping) checked at runtime | none; engineering only |
| L2 | empirically validated: differential, property, mutation, SymPy | `[numerical: …]`, `[Computation: …]` |
| L3 | mathematically specified and proven in general | `[Lean: decl]` |
| L4 | individual result accepted by a kernel-checked sound checker | **new**: `[Certified: cert_id]` |
| L5 | L4, with numerical enclosure bounds inside the certified statement | `[Certified: cert_id, enclosure]` |
| L6 | refinement + execution + compilation verified | not offered (the Lean compiler is unverified); kernel-mode L4/L5 is the strongest guarantee available here |

SymPy stays: it is an *independent method*, so it catches specification errors that a Lean proof of the
wrong statement would not. It is classed L2, never L4.

### 2.6 Physics → mathematics is a ledger, not a proof
Every certified result names its `spec_id`. Every spec carries an assumption ledger: physical model, domain
restrictions, units/dimensions, conventions (signs, normalisations; PAPER_STANDARD §5). Units: Pint at runtime
(L1); formally, a dimension exponent vector in ℤ⁷ attached to IR nodes and checked in Lean. First check what
Physlib already defines for units, and reuse it if it fits.

### 2.7 Uniqueness and other properties need their own certificates
- Solution: `A x = b`, checked exactly.
- Uniqueness: a left inverse `B` with `B A = 1`. Then `A x = A y → x = y` (demonstrated, Appendix A).
- Positive definiteness: `A = L D Lᵀ`, with `L` unit lower triangular and `D` diagonal with `D > 0`.
- Singular case: a kernel basis `K` with `A K = 0` plus a rank certificate (a nonsingular minor).

---

## 3. The custodes: gates on the gates

Each gate is a script in `custodes/gates/` with a fixture directory `custodes/gates/fixtures/<gate>/`
of planted violations. CI runs every gate on the corpus (must pass) and on every fixture (must fail).

| Gate | Checks | Planted fixtures it must catch |
|---|---|---|
| **G0 Meta-gate (the gates on the gates)**, run first | every gate has ≥ 1 fixture and has failed on all of them in this CI run | a gate with an empty fixture directory |
| **G1 Forbidden-token scan** | `sorry`, `admit`, `native_decide`, `axiom`, `implemented_by`, `@[extern]`, `unsafe`, `debug.skipKernelTC`, `opaque` with implementation | one file per token, including inside `macro`/`notation` |
| **G2 Axiom audit** (with coverage) | a Lean metaprogram walks *every* declaration in the library with `Lean.collectAxioms`. It requires axioms ⊆ the standard three, rejects `axiom`/`unsafe`/`partial`/`implemented_by`/`extern` declarations, and reports N declarations / N audited, replacing the hand-written `#print axioms` lines. **Coverage**: every `.lean` file is either a library module that the library root imports or a declared standalone file; anything else is an orphan that is never built. **Vacuity**: statements whose conclusion is `True` are reported | a `sorry` hidden behind a `def`; a custom `axiom`; a `native_decide` lemma used three levels deep; an `implemented_by` def; a file that fails to compile; an orphan file and an unimported module |
| **G3 Independent replay** | export `.olean` environments and re-check them with an independent kernel (`lean4checker` first; then lean4export + nanoda_lib or lean4lean once their maturity is confirmed) | an environment tampered with after elaboration |
| **G4 Statement registry** | `registry/<target>.toml`: paper tag → declaration name → kernel `Expr` hash and sha256 of the pretty-printed type. CI fails if a cited declaration is unresolved, ambiguous or vacuous, if its statement changes without a registry update in the same commit, or if an entry goes stale. **Satisfiable hypotheses**: a cited declaration with ≥ 1 binder needs a witness `<decl>_sat` whose type the kernel checks (`isDefEq`) against the resolver-generated existential closure of its binders (data/instance binders → `∃`, Prop binders → `∧`), with axioms ⊆ the standard three; this rejects citations whose hypotheses were never shown jointly satisfiable, but it does not judge whether the hypotheses are the paper's. A closure with no hypothesis conjunct over types with a synthesizable `Nonempty` is discharged by a term the kernel checks (`addDecl`); a target may set `[papers] vacuity = "warn"` to report missing witnesses during a staged rollout (liorhybrid: 66 outstanding), while a wrong witness or bad axiom still fails | unresolved tag; ambiguous tag; vacuous citation; changed statement; a change the pretty-printer hides (`(2 : ℕ) = 2` → `(2 : ℤ) = 2`, both print `2 = 2`); stale entry; contradictory hypotheses (`n < 2`, `3 < n`) with no witness; missing witness; witness of the wrong type; witness that is an `axiom`; a binder over `Empty` (no automatic discharge); hypothesis-free data binders (discharged automatically); warn mode |
| **G5 Certificate acceptance and corruption suite** | corrupt the result, certificate, input, dimensions, serialized values, `spec_id`, schema version; all must be REJECT | the corruption suite itself (§4, P1) |
| **G6 Python checks** | runs every check in an isolated copy; requires exit 0 and parsed `PASS = total, FAIL = 0` | a script that prints PASS but exits 1; one that crashes before printing; one with FAIL=1 |
| **G7 Reproducibility pins** | clean-clone rebuild; Lean toolchain, Mathlib and Physlib SHAs pinned; Python lock with hashes (Nix later) | an unpinned dependency; a lock mismatch |
| **G8 Tool scope** | each tool run carries a scope certificate (`custodes.toolcert/1`): it checked exactly the files and families it declared, at its pinned version and interpreter, against the current file hashes; a violation passes only as WAIVED under a logged override | an undeclared or dropped file; Z3 on a family it is not allowed; a version off its pin; a stale file hash; an edited override log |

Numbering since rev. 11: the meta-gate, formerly G8, is G0; the tool-scope gate, formerly G9, is G8.

G4 targets the largest real risk in this repo: Lean proves something true but different from the paper's claim
(PAPER_STANDARD D4). No kernel catches that, so the registry makes every change of statement visible and
reviewable.

---

## 4. Phases (gated by exit criteria, not calendar)

The phases below are the original bootstrap design. The release roadmap from v0.1.6 through the v0.2 milestone
(certificate families, then hardening, then semiotics corpora) is in the Roadmap section of `README.md`, with the
plans in `docs/plans/V0.1.6_PLAN.md`, `V0.1.8_PLAN.md` and `V0.2_PLAN.md`.

### P0: Custodes bootstrap on the existing corpus (about 2 weeks)
- Pin Physlib by SHA in `lakefile.toml`.
- `lean4/ProofHierarchy.lean`: replace `native_decide` with `decide +kernel` / `norm_num`, bring it into a Lake
  library, or mark it out of scope in writing.
- G0, G1, G2, G6 and G7, with fixtures; G4 (`registry/liorhybrid.toml`) seeded from the existing `[Lean: …]` tags in the two canonicalization papers.
- CI workflow `ci/verify.yml`: build the target and `custodes/lean`, run the gates and the Python runner.
- **Exit:** CI green on the corpus and red on every fixture. The README's "413 theorems, axioms standard" claim
  is regenerated by G2, not hand-maintained.

### P1: Exact linear-algebra certificates (the first milestone, about 3 weeks)
- Lean `custodes/lean/Custodes/LinAlg.lean`: `checkSol_sound`, `leftInv_unique`, `ldlt_posDef_sound`, `kernel_rank_sound`.
- Canonical data schema v1 (§2.3), with a JSON Schema and a Lean template per `spec_id`.
- Python producer: `python-flint` `fmpq_mat` solve, inverse and LDLᵀ → certificate → generated `.lean` → `lake env lean` → verdict + provenance.
- G5 corruption suite; Hypothesis generates random systems, both singular and nonsingular.
- Benchmark the kernel's cost against n and denominator size (32×32 Hilbert: about 2 s over a 6 s baseline import; find the limits at n = 64 and 128).
- **Exit:** 100 % of corruptions are rejected; every accepted certificate passes G2 and G3; documented size limits.
- **Status (2026-12-14):** done. Pivoted LU (`P A = L U`, swaps checked in the kernel), `Q.singular`, and the
  generator for singular and nonsingular systems (Hypothesis property checks; seeded certificates in G5) are in.
  G3 replays the library and every certificate with `leanchecker` and nanoda. Size limits are measured:
  det, inverse and unique-solve ACCEPT at n = 128 in under 5.3 GB, and pivoted det in 5.7 GB. Also added: ℚ(i) → ℂ transport, rank/nullity, and the target's algebras
  (Pauli/biquaternions, Cl(3,0), octonions, Killing forms of gl(2)/su(2)/su(3), Lorentz/SL(2,ℂ)/U(2)/SU(2),
  Kronecker/partial trace, Hodge Betti numbers, finite monoids). See `docs/P1_REPORT.md`.

### P2: IR v0 with Lean semantics (about 4 weeks)
- Lean `inductive Expr` (ℚ constants, variables, `+ − ×`, `pow ℕ`, matrices), `eval : Env → Expr → ℚ`, and a
  dimension annotation with a typing judgment.
- Python mirror (parser, validator, evaluator). Differential tests against Lean `eval` count as L2.
- Certificates for identities: a polynomial identity checked by a normalizer with a soundness proof in Lean (or by
  `ring`, when the statement is generated as a theorem).
- **Exit:** Python and Lean agree on all Hypothesis-generated expressions; the kinetic-energy example from the
  proposal is certified with its units.

### P3: Interval and numerical certificates (about 6 weeks)
- Lean `RatInterval` with enclosure soundness; Arb → dyadic → Lean recheck.
- Targets drawn from this repo: certified enclosures of the Schmidt weights `(1 ± v)/2` and of the Hermitian
  2×2 and 4×4 spectra used in `Entanglement.lean`; root isolation by sign change plus a derivative bound.
- Run Gappa and FPTaylor as bound generators only (§2.4).
- **Exit:** at least one paper claim currently tagged `[numerical]` is upgraded to `[Certified: …, enclosure]`.

### P4: Integration into papers and SOP release (about 3 weeks)
- `custodes/proof_artifacts/<cert_id>/`: canonical input, certificate, generated `.lean`, verdict, provenance.
- Amendments to PAPER_STANDARD: the `[Certified]` tag in §5, the gates G0–G8 in §7, and in §9 "every `[Certified]`
  artifact replays from a clean clone".
- Audit what is still trusted; publish the final TCB table.

Order matters. P2 and P3 use the P1 pipeline, and P1 must not start before P0's gates exist. That ordering is
the bootstrap.

---

## 5. Layout (self-contained; can be split into its own repository)

`custodes/` lives at the top level of Liorhybrid for now but depends on nothing outside itself. It can be
extracted with its history using `git subtree split --prefix=custodes`. Liorhybrid is its first **target**:
a project whose Lean corpus and Python checks the gates audit.

```
custodes/
  README.md
  lean/                         own Lake project, Mathlib pinned to the targets' version (v4.35.0)
    lean-toolchain, lakefile.toml
    Custodes/{LinAlg,Interval,IR,Units}.lean    certificate checkers + soundness theorems
    Audit/AxiomAudit.lean       G2 metaprogram; run inside a target with `lake env lean`
  python/custodes/{ir,producers,lean_bridge,serialize}/
  gates/g0_meta.py .. g8_scope.py + fixtures/g0..g8/   each gate takes a target path; fixtures are planted violations
  schemas/                      JSON Schema per spec_id/version
  targets/liorhybrid.toml       path to the target Lake project, its Python checks, its registry
  registry/liorhybrid.toml      G4: paper tag -> declaration -> statement hash
  proof_artifacts/              certificates + provenance
  ci/verify.yml                 copied to .github/workflows/ of whichever repo hosts custodes
  docs/{PLAN.md, SOP.md, TCB.md}
```

The checker library needs its own Mathlib build (fetched with `lake exe cache get`). In return the
guards are kept apart from what they guard: a target cannot edit the gates that check it.

---

## 6. SOP rules (draft of `SOP.md`)

1. No `sorry`, `admit`, `native_decide` or new axioms in anything cited; G2 is authoritative and G1 is advisory.
2. A result is `[Certified]` only if the kernel accepted it, G2/G3 pass on it, and its artifact replays from a clean clone.
3. The certificate statement contains the data as literals; hashes are provenance only.
4. Any failure, timeout or unexpected output is REJECT. The pipeline has no "warning, accepted" path.
5. Differential, property and SymPy checks are L2 and are reported as L2.
6. Every `spec_id` has an assumption ledger, units and domain restrictions.
7. Statement changes to registered declarations need a registry diff in the same commit, reviewed by the adjudicator.
8. External solvers are producers, never judges.
9. Every gate has fixtures and is seen failing in CI.
10. Mathematical correctness is reported separately from the empirical validity of the physical model.

---

## 7. Open risks

- **Kernel cost**: denominators grow (Hilbert, Gaussian elimination); P1 benchmarks must establish where kernel
  mode stops being practical. Fallbacks: modular or fraction-free certificates, or splitting one certificate into many.
- **Independent kernels**: nanoda (bundled `nanoda_bin` 0.4.19) checks Mathlib-scale closures here; the custodes library closure has 27 683 declarations. The bundled `lean4lean` cannot read this toolchain's `.olean` files ("incompatible header"), so it is not used. nanoda does not accept unsafe or partial definitions, so G3 leaves them out of the roots and lists them; no safe constant can refer to them.
- **Diagnostics**: Lean prints "failed to reduce" both for a false certificate and for a stuck evaluation
  (Appendix A). That is sound (both are REJECT), but diagnostics need a separate `#eval` of the checker.
- **Physlib churn**: pin, and update deliberately with G4 diffs.
- **Statement fidelity** stays a human judgment. G4 makes changes visible; the three-person audit judges them.

---

## Appendix A: feasibility test (run 2026-12-13, Lean v4.35.0, Mathlib v4.35.0)

```lean
import Mathlib

def checkSol {n : ℕ} (A : Fin n → Fin n → ℚ) (x b : Fin n → ℚ) : Bool :=
  decide (∀ i, (∑ j, A i j * x j) = b i)

theorem checkSol_sound {n : ℕ} (A : Matrix (Fin n) (Fin n) ℚ) (x b : Fin n → ℚ)
    (h : checkSol A x b = true) : A.mulVec x = b := by
  funext i
  have := of_decide_eq_true h
  simpa [Matrix.mulVec, dotProduct] using this i

def A3 : Matrix (Fin 3) (Fin 3) ℚ := !![2, 1, -1; -3, -1, 2; -2, 1, 2]
def b3 : Fin 3 → ℚ := ![8, -11, -3]
def x3 : Fin 3 → ℚ := ![2, 3, -1]
def B3 : Matrix (Fin 3) (Fin 3) ℚ := !![4, 3, -1; -2, -2, 1; 5, 4, -1]

theorem cert_ok  : A3.mulVec x3 = b3 := checkSol_sound _ _ _ (by decide +kernel)
theorem left_inv : B3 * A3 = 1 := by decide +kernel
```

| Test | Result |
|---|---|
| `cert_ok`, `left_inv` | accepted; `#print axioms`: `[propext, Classical.choice, Quot.sound]` |
| corrupted solution (`x₃ = −1/7`) | checker returns `false`; that is proven by the kernel |
| false claim `[[1,2],[3,4]]·[1,1] = [3,8]` | rejected |
| plain `decide` (no `+kernel`) | **stuck** in the elaborator on Mathlib's `ℚ`/`Finset.sum`; `+kernel` is required |
| 16×16 / 32×32 Hilbert systems with ℚ right-hand sides | accepted; 6.2 s / 8.0 s wall time, of which about 6 s is the `import Mathlib` baseline |
