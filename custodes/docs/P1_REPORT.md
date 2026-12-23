# Phase 1 report: exact certificates and the algebras in use

Run: 2026-12-13, Lean v4.35.0, Mathlib v4.35.0 (`56a0058`), Python 3.13, sympy 1.14.0, python-flint 0.9.0.

## What a result is now

A Python computation becomes a result only through this chain:

1. **Producer (untrusted).** `custodes/python/custodes_cert` computes with python-flint or `Fraction` and
   writes a certificate in canonical JSON v1. Scalars are strings: rationals `"p/q"` in lowest terms, Gaussian
   rationals `[re, im]`, no floats. A sha256 over the canonical form is provenance only.
2. **Emitter.** Every `spec_id` has one fixed Lean template. The data enters only as literals, so the kernel
   checks exactly the numbers in the file.
3. **Kernel.** `theorem cert : check … = true := by decide +kernel`, then
   `theorem result : <Mathlib statement> := <soundness theorem> cert`.
4. **Audit.** `#print axioms result` must be within {propext, Classical.choice, Quot.sound}.
   G3 then replays `result` and its whole dependency closure with Lean's kernel and an independent kernel
   (below).
5. **Verdict.** `ACCEPT` (exit 0), `REJECT` (1: the kernel refused), or `ERROR` (2: anything else). Only
   `ACCEPT` is a result. The verdict records the certificate and Lean-file hashes, toolchain, manifest hash, git
   HEAD and library versions.

## Lean library `Custodes` (14 modules, 363 declarations, 211 theorems; G2: standard axioms only)

| Module | Content | Bridge to Mathlib |
|---|---|---|
| `Scalar/QI` | ℚ(i): a computable field (kernel-evaluable), star ring, `I² = −1` | injective star-ring hom `toCHom : QI →+* ℂ` |
| `Matrix/Basic` | checkers + soundness over any field with decidable `=`: product, solution, unique solution (left inverse), inverse, determinant (Leibniz and LU), kernel vector (singularity), trace, Hermitian, unitary | statements about `Matrix` |
| `Matrix/Transport` | ℚ(i) results read in ℂ: product, Hermitian, unitary group, det, inverse, unique solution; **positive definiteness** from `A = L D L†` (generic over any `RCLike` target; ℚ→ℝ and ℚ(i)→ℂ) | `Matrix.PosDef` over ℝ, ℂ |
| `Matrix/Rank` | **nullity certificate** `(N, P, Q, R)`: `AN = 0`, `PN = 1`, `R(AQ) = 1`, `k + r = n` | `finrank (ker (toLin' A)) = k`, `finrank (range) = r` |
| `Algebra/Pauli` | M₂(ℚ(i)): σx, σy, σz, eᵢ = −iσᵢ, `carrier(Z) = Z₀ + Σ Zᵢeᵢ` (conventions of `CalChecks/Basic`); all relations kernel-decided; `det carrier = ΣZ²` | **biquaternions** `ℍ[ℚ(i)] → M₂`: multiplicative, additive, injective (explicit left inverse), `det = normSq` |
| `Algebra/Cl3` | **Cl(3,0)** in the blade basis (8 blades, sign by swap count); `γᵢ² = 1`, anticommutation, `(e₁₂₃)² = −1`; all 64 blade products match Pauli products | `toM2` multiplicative, additive, injective; `CliffordAlgebra.lift` from Mathlib's `CliffordAlgebra (weightedSumSquares ℚ 1)` agrees on generators |
| `Algebra/Octonion` | **octonions** by Cayley–Dickson over `ℍ[R]` | for every commutative ring: left/right alternativity, flexibility, `N(xy) = N(x)N(y)`; over ℚ: non-associative, `eₖ² = −1`, exactly 7 of 35 imaginary triples associate (the Fano lines), the other 28 anti-associate |
| `Algebra/Killing` | ad-matrices on gl(n) | `kill X Y = killingForm` (Mathlib's, n = 2, 3). **gl(2)/su(2)**: κ(σᵢ, σⱼ) = 8δᵢⱼ. **su(3)**: Gell-Mann (λ₈′ = diag(1,1,−2)) Hermitian, traceless, tr(λₐλ_b) = 2δ (6 for λ₈′), κ = 12δ (36 for λ₈′) |
| `Algebra/Lorentz` | **Minkowski / SL(2,ℂ) / U(2) / SU(2)**: `herm x = Σ xμσμ`, `det herm = x₀² − x₁² − x₂² − x₃²`, Pauli completeness, `M herm(x) M† = herm(Λ(M) x)` with `Λμν = ½ tr(σμ M σν M†)`; `checkLorentz` (ΛᵀηΛ = η, Λ₀₀ > 0, det = 1), `checkSpin`, `checkSL2/U2/SU2` | Lorentz over ℝ (preserves the Minkowski form), `SpecialLinearGroup (Fin 2) ℂ`, `unitaryGroup`, `specialUnitaryGroup`; worked: boost diag(2, ½), rotations diag(i, −i) and (3/5, 4/5) |
| `Algebra/Kronecker` | **ℂ²⊗ℂ²** partial traces | `Tr₂(A⊗B) = tr B · A`, `Tr₂ \|J⟩⟩⟨⟨J\| = JJ†`, `Tr₁ \|J⟩⟩⟨⟨J\| = (J†J)ᵀ`, `(A⊗B)\|J⟩⟩ = \|AJBᵀ⟩⟩`, closure of product carriers; certified checks transported to ℂ |
| `Algebra/Hodge` | **Hodge** 1-Laplacian `L₁ = ∂₁ᵀ∂₁ + ∂₂∂₂ᵀ`, `∂₁∂₂ = 0` | **certified Betti numbers** via nullity: hollow triangle b₁ = 1, filled b₁ = 0 (same orientation as `docs/paper/nlemmas/Hodge.lean`) |
| `Finite/Monoid` | **finite monoids** from Cayley tables; commutativity; idempotent count; faithful representation `ρ` into transformation monoids | `Monoid (Fin n)`; `Fin n →* Function.End (Fin k)`, injective (the setting of `MonCert`) |

Each module's hard-coded claims are recomputed independently in `custodes/python/check_algebra.py` by a
different route: sympy matrices, `sympy.algebras.Quaternion`, ad-matrices *and* the closed form
κ(X,Y) = 2n·tr(XY) − 2·trX·trY, and Sylvester minors. Result: **PASS=296 FAIL=0**.

## Certificate specs (`custodes_cert.specs`)

| spec_id | data | `result` statement |
|---|---|---|
| `Q.unique_solve` | A, B, x, b | `A *ᵥ x = b ∧ ∀ y, A *ᵥ y = b → y = x` |
| `Q.inverse` | A, B | `A * B = 1 ∧ B * A = 1 ∧ A⁻¹ = B ∧ IsUnit A.det` |
| `Q.det` | A, L, U, d, optional swaps (pivoted: `P A = L U`) | `A.det = d` |
| `Q.posdef` | A, L, d | `(A.map (Rat.cast : ℚ → ℝ)).PosDef` |
| `Q.nullity` | A, N, P, Q, R, k, r | `finrank ℚ (ker (toLin' A)) = k ∧ finrank ℚ (range (toLin' A)) = r` |
| `QI.unitary` | A | `toCM A ∈ unitaryGroup (Fin n) ℂ` |
| `QI.posdef` | A, L, d | `(toCM A).PosDef` |
| `QI.spin` | M, Λ | `det M = 1`, `M herm(x) M† = herm(Λx)` for every x, Λ proper orthochronous Lorentz over ℝ |
| `Fin.monoid` | T, e | associativity and two-sided unit of the table |
| `Q.singular` | A, x | `x ≠ 0 ∧ A *ᵥ x = 0 ∧ A.det = 0` |

All 11 example certificates (`python/examples/`) are ACCEPTed. `check_certs.py` re-derives each claim in sympy
without sharing code with the producers: **PASS=21 FAIL=0**.

**Pivoting** (`Matrix/Pivot.lean`).
- The producer records the row swaps made at zero pivots.
- The kernel rebuilds the row order from the swaps (`piL`, list operations), checks the emitted permuted
  matrix row by row against it (`PermRows`), and runs the row-split elimination check on `P A`.
- The permutation is the product of the swaps as `Equiv.swap`s, so it is a permutation by construction.
  Its sign is `(-1)^k` by `sign_mul`/`sign_swap`, and `det_permute` gives `det A = dz/dd`
  (`det_of_elimPiv`).
- The matrix-path engines do not take swaps: a pivoted certificate sent to them is an ERROR.
- `examples/det_pivot.json` has 3 swaps (odd sign).

**Singularity** (`singular_of_intZ`). The certificate is an integer kernel vector, checked with one n×1
list product. The matrix-path version is `checkKernel_sound`.

**Generated systems.**
- `custodes_cert/gen.py` makes random square systems over ℚ: nonsingular, nonsingular with
  `A[0][0] = 0` (forcing a swap), and singular (a rational combination of the other rows, inserted at a
  random row; n = 1: the zero matrix).
- `check_generated.py` (Hypothesis, derandomized, 300 examples, n = 1–6) checks every producer's claims in
  sympy: **PASS=2483 FAIL=0**. A planted producer bug (L's multipliers not moved on a swap) gives 43 FAILs.
- G5 also sends 8 seeded generated certificates (pivoted det, singular, inverse, unique solve; n = 3–6)
  through the kernel and the corruption suite.

## G5: acceptance and corruption suite

For each accepted certificate, G5 checks two kinds of corruption:

- **Value corruptions.** A result, witness or input entry is changed and the sha256 **re-sealed**. These must
  reach the kernel and be REJECTed by it; an ERROR counts as a G5 failure ("caught for the wrong reason").
- **Structural corruptions.** These must be refused before the kernel: stale hash, schema version, unknown
  spec_id, relabelled spec_id, non-canonical rational `2/4`, float, dropped row.

On `targets/custodes.toml`: **19/19 ACCEPT; 185/185 corruptions caught as expected** (55 value corruptions,
all REJECTed by the kernel; 130 structural). That is 11 examples plus 8 seeded generated certificates.
- Pivoted `Q.det` adds two value corruptions: the last swap dropped, and the last swap redirected to
  another row.
- `Q.singular` adds the zero witness `x = 0`, which satisfies `A x = 0` for every A.
- Its input and witness corruptions are aimed so that they falsify the claim: `A[0][j]` is changed with
  `x[j] ≠ 0`, and `x[j]` is changed with column j of A nonzero.
- A first, unaimed version changed `A[0][0]` of a generated certificate with `x[0] = 0`. That left
  `A x = 0` true, the kernel correctly ACCEPTed it, and G5 flagged it. The fault was the corruption, not the
  checker. G8 now also supervises G5 with 7 planted fixtures (wrong result,
stale hash, float, unknown spec, malformed JSON, no certificates, valid + corruptions).
G8 total: **58/58** fixtures.

Custodes is now a gate target of its own (`targets/custodes.toml`), with these results:

- **G1** PASS (16 files).
- **G2** PASS (363 declarations). The two metaprogram fragments `gates/*_body.lean` are declared as
  `templates`; G2's orphan check had flagged them correctly.
- **G5** PASS.
- **G6** PASS (2 scripts, 313 checks).
- **G7** PASS (python-flint and sympy pinned).
- **G4** SKIP: there are no papers. `run_gates.py` prints SKIP, never PASS.

## G3: independent replay

The toolchain (v4.35.0) ships `leanexport` (lean4export 3.1.0), `leanchecker` and `nanoda_bin` 0.4.19.
nanoda is a separate implementation of the Lean 4 type checker, written in Rust. It shares no code with
Lean's C++ kernel. The bundled `lean4lean` binary is not usable: it reports "incompatible header" on every
`.olean` of this toolchain.

For each unit, G3 does the following.

1. **Export.** The driver `gates/replay/ExportModules.lean` exports every constant the unit defines,
   together with its full dependency closure down to the axioms. Unlike `leanexport`'s default it includes
   internal and private names, which the default skips.
   - The units are: the library modules; each certificate, compiled from the emitted file to an `.olean`;
     and the standalone files.
   - Unsafe and partial constants, such as the compiler's `_unsafe_rec` auxiliaries, are left out and
     listed in the gate output. The kernel never lets a safe constant refer to them.
2. **Python scan of the export.**
   - Every root must be present in the export.
   - The axioms in the closure must be ⊆ {propext, Classical.choice, Quot.sound}.
3. **`leanchecker --from-export`.** Lean's kernel replays the export into an empty environment. This
   catches declarations that never went through the kernel, e.g. through `debug.skipKernelTC`.
4. **`nanoda_bin`.** The independent kernel checks the same export, with the same three axioms permitted
   and the Nat/String literal extensions on.
   - It must report "no typechecker errors".
   - The number of declarations it checked must equal the number in the export.

| Fixture (`gates/fixtures/g3`) | Expected | What catches it |
|---|---|---|
| `pass_decide`: `decide`, `rfl` on 2²⁰⁰, a private theorem, a `partial def` | PASS | its `_unsafe_rec` is reported as skipped |
| `fail_env_hack`: `bad : 1 = 2` added with `debug.skipKernelTC`, used by `result` | REJECT | leanchecker and nanoda (G2 cannot see this: no axiom is involved) |
| `fail_custom_axiom` | REJECT | export axiom scan, nanoda |
| `fail_native_decide` | REJECT | export axiom scan (`result._native.native_decide.ax_1_1`), nanoda |
| `fail_tampered_export`: one literal of a `decide` statement changed in the export | REJECT | leanchecker and nanoda |
| `fail_missing_module`: a declared file is absent | REJECT | the gate (fail-closed) |

Results on the custodes target, 817 s in total (2026-12-14 run):

| Unit | Roots | Closure (declarations) | Axioms in closure | leanchecker / nanoda |
|---|---|---|---|---|
| library, 18 modules | 721 (+3 `_unsafe_rec` skipped) | 27 770 | standard 3 | accept / accept |
| 11 certificates in `python/examples` | 4–58 each | 2 390–22 288 | standard 3 | accept / accept |

Results on the liorhybrid target, 4141 s in total with a 10.5 GB peak:

| Unit | Roots | Closure (declarations) | Axioms in closure | leanchecker / nanoda |
|---|---|---|---|---|
| libraries `CalChecks`, `ProofHierarchy` (19 modules) | 1005 | 69 922 | standard 3 | accept / accept |
| 24 standalone files in `docs/paper/nlemmas`, 7 batches | 5 577 in total (+10 `_unsafe_rec` skipped) | 5 310–64 653 per batch | standard 3 | accept / accept |

Results on the physcheck target (the Physlib cross-check), 77 s wall in total (2026-12-14 run, tree of
commit 89db08e, 15 GB cloud container, after a one-time build):

| Unit | Roots | Closure (declarations) | Axioms in closure | leanchecker / nanoda |
|---|---|---|---|---|
| library `PhysCheck` (1 module) | 118 (+2 `_unsafe_rec` skipped) | 18 682 | standard 3 | accept / accept |

The standalone files compile independently, and several define the same names (each `semigroup/MonoidCounts_*`
carries its own copy of `MonCert`). G3 reads each `.olean`'s own names (`replay/ModuleNames.lean`) and
groups the files first-fit into batches with no shared names. Each batch is exported once, so a batch
imports Mathlib once.

**What G3 still trusts.**
- Both kernels read the same export. A bug in lean4export, or in the `.olean` reader it uses, that changed a
  declaration consistently would be seen by both. The check that every root is present guards only
  against omission.
- With the Nat extension on, `Nat` literal arithmetic is nanoda's own implementation, separate from Lean's
  GMP path. A shared arithmetic error would have to occur in both.
- G3 checks proofs, not statements. Whether a statement means what the paper says is still G4 and the
  adjudicator's job.

## Kernel cost (random integer matrices, entries in [−9, 9]; full run = emit + `lake env lean` + audit)

| n | spec | kernel run | cert size | max digits num / den |
|---|---|---|---|---|
| 4 | unique_solve / det / inverse | 6.3 / 5.7 / 5.4 s | 0.5 / 0.4 / 0.4 kB | 4 / 4 |
| 8 | unique_solve / det / inverse | 6.4 / 6.1 / 6.1 s | 2.0 / 1.3 / 1.8 kB | 9 / 9 |
| 16 | unique_solve / det / inverse | 11.9 / 12.0 / 11.4 s | 11.3 / 6.0 / 10.6 kB | 17 / 18 |
| 32 | unique_solve / det / inverse | 56.6 / 56.4 / 50.8 s | 90 / 38 / 88 kB | 41 / 40 |
| 40 | det | 87 s, peak RSS 13.1 GB | 69.5 kB | 54 / 52 |
| 48 | det, unique_solve | **killed for memory** (13.5 GB peak, exit 137, after 110–140 s); runner verdict ERROR | 115 / 317 kB | 67 / 66 |
| 64, 128 | n/a | not attempted on this engine; see Scaling below | 265 kB–6.6 MB | 91 / 90 (64), 202 / 200 (128) |

The table above is the first engine: `Matrix (Fin n) (Fin n) ℚ` literals checked by one `decide` over
`Finset.sum`. Its peak resident memory on Q.det was 7.3 GB at n = 16, 11.0 GB at n = 32 and 13.1 GB at n = 40.
About 7 GB of that was the baseline of `import Mathlib`. On this 15 GB machine its single-shot limit was
n ≈ 40. Every larger attempt failed closed (ERROR, never ACCEPT).

### Scaling (all runs: random integer matrices, entries in [−9, 9]; time = emit + `lake env lean` + axiom audit; memory = peak RSS of the Lean process)

Three changes, in order:

1. **Narrow imports.** Every `Custodes` module imports only the Mathlib modules it uses (found with
   `#min_imports`, then checked by building). The `import Custodes` baseline fell from 6.6 GB to 2.85 GB
   and the build from 9061 to 2471 jobs. Matrix engine, n = 32 det: 61.5 s / 7.2 GB, down from 11.0 GB.
2. **Row bands** (`Matrix/Band.lean`). `mulRows A B C lo hi` checks rows `lo ≤ i < hi` of `A*B = C`;
   `mulRows_trans` chains bands. Matrix engine, n = 48 det with 4-row bands: ACCEPT, 732.6 s, 8.36 GB.
   Previously it was killed at 13.5 GB.
3. **Integer-list engine** (`Matrix/IntList.lean`, `Matrix/IntCert.lean`), now the default for Q.det,
   Q.inverse and square Q.unique_solve.
   - Data are `List (List ℤ)` with one `def` per row. Kernel arithmetic is GMP on `ℤ` literals, through
     structural recursion (`dotL`, `mulL`).
   - Bridge theorems (`mulL_toMat`, `ratMat_mul`) carry the checked list identity to a `Matrix … ℚ`
     statement.
   - The determinant certificate is an elimination certificate: `M·A = U` with `M = L⁻¹` unit lower and
     `U` upper. Each row of `M` and of `U` is stored over its own denominator, so `det A = ∏ Uᵢᵢ`
     (`det_of_elim`).
   - Row `i` of `M` and of `U` divides the leading minor `Δᵢ₋₁`, so entries stay at Hadamard size:
     202 digits at n = 128. A common denominator per matrix (lcm of the minors) ran to thousands of digits.
   - The product identity is split into one kernel declaration per row (`RowsOK` / `RowsMul`, with
     `det_of_elimRows` and `checkInvZ_of_rows`). The kernel cache holds one row of n² products at a time,
     and the row proofs are assembled propositionally, with no kernel evaluation.

| n | spec | integer list, one `decide` | integer list, one declaration per row |
|---|---|---|---|
| 32 | det | 10.3 s / 3.38 GB | 9.2 s / 3.03 GB |
| 48 | det | 24.9 s / 4.39 GB | n/a |
| 64 | det | 43.3 s / 6.42 GB | 43.4 s / 3.51 GB |
| 64 | inverse | 60.3 s / 8.57 GB | 56.9 s / 3.38 GB |
| 64 | unique_solve | n/a | 58.9 s / 3.39 GB |
| 96 | det | 108.9 s / 10.73 GB | n/a |
| 128 | det | **killed for memory** (13.63 GB, exit 137), runner verdict ERROR | **321.1 s / 5.22 GB, ACCEPT** |
| 128 | inverse | n/a | **444.4 s / 4.70 GB, ACCEPT** |
| 128 | unique_solve | n/a | **438.3 s / 4.70 GB, ACCEPT** |
| 64 | det, pivoted (1 swap) | permutation in one `decide`: 45.1 s / 4.68 GB | n/a |
| 128 | det, pivoted (1 swap) | permutation in one `decide`: 330.0 s / **13.52 GB** | **341.4 s / 5.70 GB, ACCEPT** |

Every ACCEPT above printed `[propext, Classical.choice, Quot.sound]`.

With rows split out, memory grows slowly: 3.0 → 3.5 → 5.2 GB from n = 32 to 128, against the 2.85 GB
baseline. Time grows roughly as n³ times the bignum cost of the entries. The n = 128 Q.det certificate is
2.19 MB of JSON, and the generated n = 128 unique-solve Lean file is 3.76 MB. On this machine the limit is
now set by time, not memory; n = 128 is about 5–7.5 minutes per certificate.

## Limits and open items

- **Cl(3,0) injectivity over ℚ.** `toM2` is injective on the blade model. That Mathlib's
  `CliffordAlgebra Q3Q → M₂` is injective over ℚ is not proved here; CalChecks proves it over ℝ.
- **A wrong witness can show up as "failed to reduce" rather than "false".** The runner classifies both as
  REJECT. This was seen with the hand-written Hodge range witness, which was wrong and was rejected.
- G5 has no planted case of a *weak spec*, i.e. a checker that ignores part of its data, because the
  library contains none to plant. The value-corruption rule (every role must be REJECTed by the kernel) is the
  standing test for that.

## Reproduce

```
cd custodes/lean && lake build                         # library
python3 custodes/python/check_algebra.py               # PASS=296 FAIL=0
python3 custodes/python/check_certs.py                 # PASS=21 FAIL=0
python3 custodes/python/check_generated.py             # PASS=2483 FAIL=0
python3 -m custodes_cert.run python/examples/X.json    # from custodes/python
python3 custodes/run_gates.py                          # G0 (called G8 when this report was written), then the targets
```
