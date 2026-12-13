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
| `Q.det` | A, L, U, d | `A.det = d` |
| `Q.posdef` | A, L, d | `(A.map (Rat.cast : ℚ → ℝ)).PosDef` |
| `Q.nullity` | A, N, P, Q, R, k, r | `finrank ℚ (ker (toLin' A)) = k ∧ finrank ℚ (range (toLin' A)) = r` |
| `QI.unitary` | A | `toCM A ∈ unitaryGroup (Fin n) ℂ` |
| `QI.posdef` | A, L, d | `(toCM A).PosDef` |
| `QI.spin` | M, Λ | `det M = 1`, `M herm(x) M† = herm(Λx)` for every x, Λ proper orthochronous Lorentz over ℝ |
| `Fin.monoid` | T, e | associativity and two-sided unit of the table |

All 9 example certificates (`python/examples/`) are ACCEPTed. `check_certs.py` re-derives each claim in sympy
without sharing code with the producers: **PASS=17 FAIL=0**.

## G5: acceptance and corruption suite

For each accepted certificate, G5 checks two kinds of corruption:

- **Value corruptions.** A result, witness or input entry is changed and the sha256 **re-sealed**. These must
  reach the kernel and be REJECTed by it; an ERROR counts as a G5 failure ("caught for the wrong reason").
- **Structural corruptions.** These must be refused before the kernel: stale hash, schema version, unknown
  spec_id, relabelled spec_id, non-canonical rational `2/4`, float, dropped row.

On `targets/custodes.toml`: **9/9 ACCEPT; 81/81 corruptions caught as expected** (21 value corruptions,
all rejected by the kernel; 60 structural). G8 now also supervises G5 with 7 planted fixtures (wrong result,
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

## Kernel cost (random integer matrices, entries in [−9, 9]; full run = emit + `lake env lean` + audit)

| n | spec | kernel run | cert size | max digits num / den |
|---|---|---|---|---|
| 4 | unique_solve / det / inverse | 6.3 / 5.7 / 5.4 s | 0.5 / 0.4 / 0.4 kB | 4 / 4 |
| 8 | unique_solve / det / inverse | 6.4 / 6.1 / 6.1 s | 2.0 / 1.3 / 1.8 kB | 9 / 9 |
| 16 | unique_solve / det / inverse | 11.9 / 12.0 / 11.4 s | 11.3 / 6.0 / 10.6 kB | 17 / 18 |
| 32 | unique_solve / det / inverse | 56.6 / 56.4 / 50.8 s | 90 / 38 / 88 kB | 41 / 40 |
| 40 | det | 87 s, peak RSS 13.1 GB | 69.5 kB | 54 / 52 |
| 48 | det, unique_solve | **killed for memory** (13.5 GB peak, exit 137, after 110–140 s); runner verdict ERROR | 115 / 317 kB | 67 / 66 |
| 64, 128 | — | not attempted after n = 48 | 265 kB–6.6 MB | 91 / 90 (64), 202 / 200 (128) |

Peak resident memory of `lake env lean` on the Q.det certificate is 7.3 GB at n = 16, 11.0 GB at n = 32 and
13.1 GB at n = 40. About 7 GB of that is the baseline of importing Mathlib through `Custodes`. On this 15 GB
machine **the size limit of a single-shot certificate is n ≈ 40**. Every larger attempt failed closed (ERROR,
never ACCEPT).
Next: import only the needed modules, not all of Mathlib, to cut the baseline. Split the check into
row-block theorems (`A = L*U` checked one row band per declaration), so the kernel never holds one
n³-sized reduction. Then re-measure n = 64 and 128.

About 5 s of every run is loading `Custodes` + Mathlib. Above that, cost grows roughly as n³ in kernel
multiplications times the bignum cost of ~n-digit entries. Denominators grow linearly in n (Hadamard bound:
digits ≈ n·log₁₀(9√n)). At n = 128 a unique-solve certificate is 6.6 MB of JSON with 200-digit entries.

## Limits and open items

- **G3 (independent replay)** is not built. The plan's exit criterion asks that every accepted certificate also pass
  an independent kernel (`lean4checker`). Today the evidence is one kernel plus the G2-style axiom audit.
- **LU without pivoting.** The `Q.det` producer refuses a matrix with a zero leading pivot (ERROR, fail-closed);
  the benchmark resamples. A permuted certificate (`PA = LU` with the sign of P computed in the kernel) is next.
- **Singular systems.** Lean has `checkKernel` (x ≠ 0, Ax = 0 ⇒ det A = 0) and `checkNullity`. There is
  no `Q.singular` spec yet, and the Hypothesis generator for singular and nonsingular systems from the plan is
  not written.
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
python3 custodes/python/check_certs.py                 # PASS=17 FAIL=0
python3 -m custodes_cert.run python/examples/X.json    # from custodes/python
python3 custodes/run_gates.py                          # G8, then both targets
```
