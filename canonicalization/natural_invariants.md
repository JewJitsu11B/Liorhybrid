# Natural spectral invariants on matrix algebras (test T3.5)

Status: **the T3.5 conjecture is false as stated.** In both readings of "morphism" one of its
two directions fails:

- With all `*`-homomorphisms (zero map included), every natural invariant is constant. Then (a)
  holds vacuously and (b) fails.
- With injective `*`-homomorphisms only, (b) holds and (a) fails. The natural invariants are
  exactly the functions of the nonzero spectrum *with multiplicities up to a common factor*.
  A counterexample to (a) is `diag(1,1,2)` versus `diag(1,2,2)`, separated by `tr X / rank X`.

The conjecture holds exactly, (a) and (b) together, after the objects are enlarged to all
finite-dimensional C\*-algebras (Theorem 3).

Formal and computational backing:
`lean/CalChecks/NaturalInvariants.lean` (47 theorems, axioms ⊆ {propext, Classical.choice,
Quot.sound}, no `sorry`) and `python/check_natural_invariants.py` (exact arithmetic over ℚ(i),
`PASS 564 FAIL 0`). §8 lists what is formalized and what is not.

---

## 1. Setting

- `𝐅`: objects `Mₙ = Mₙ(ℂ)`, `n ≥ 1`. Morphisms `φ : Mₙ → Mₘ` are the `*`-homomorphisms:
  complex-linear, `φ(xy) = φ(x)φ(y)`, `φ(x†) = φ(x)†`. They need not be unital, and the zero
  map is allowed.
- `𝐅⁺ ⊂ 𝐅`: the same objects, with only the injective morphisms. `Mₙ` is simple and `ker φ` is a
  two-sided ideal, so `φ` is injective iff `φ ≠ 0`.
- `Pos(n) = Herm₊(n)`. Every morphism maps `Pos(n)` into `Pos(m)`: write `X = B†B`, then
  `φ(X) = φ(B)†φ(B)`. (Lean: `IsStarHom.posSemidef`.)
- A **natural invariant** along a class `𝓜` of morphisms is a family `f_n : Pos(n) → S`, with
  `S` any set, such that `f_m(φ(X)) = f_n(X)` for all `φ : Mₙ → Mₘ` in `𝓜` and all
  `X ∈ Pos(n)`.

**Reformulation.** Let `Γ_𝓜` be the graph whose vertices are the pairs `(n, X)` with
`X ∈ Pos(n)`, with an edge `(n, X) — (m, φ(X))` for each `φ ∈ 𝓜`. Then `f` is natural iff it is
constant on each connected component of `Γ_𝓜`. So the natural invariants are exactly the
functions of the component, and the question is: *what are the components?*

**Notation.** For `X ∈ Pos(n)` and `λ > 0`, `mult_λ(X)` is the multiplicity of `λ` as an
eigenvalue of `X`.

- `σ⁺(X) = {λ > 0 : mult_λ(X) > 0}` is the set of nonzero eigenvalues.
- `ρ(X)` is the **reduced nonzero spectrum**. If `X ≠ 0`, it is the function
  `λ ↦ mult_λ(X)/g` on `σ⁺(X)`, where `g = gcd{mult_λ(X) : λ ∈ σ⁺(X)}`. Also `ρ(0) = ∅`.
- Equivalently, for `X ≠ 0`, `ρ(X)` carries the same information as the probability measure
  `μ_X = (1/rank X) Σ_{λ∈σ⁺(X)} mult_λ(X) δ_λ`, the normalized nonzero spectral distribution.

`σ⁺(X)` is a function of `ρ(X)`, but `ρ(X)` is not a function of `σ⁺(X)`.

## 2. The zero morphism collapses the conjecture on `𝐅`

**Proposition 1.** Every natural invariant on `𝐅` is constant: `f_n(X) = f_1(0)` for all `n` and
all `X ∈ Pos(n)`.

*Proof.* The zero map `0 : Mₙ → M₁` is a `*`-homomorphism and sends every `X` to `0 ∈ Pos(1)`.
Naturality along it gives `f_n(X) = f_1(0)`. ∎

Consequently, on `𝐅`:

- (a) holds, vacuously, since a constant is a function of anything.
- (b) fails. Take `‖X‖` (operator norm), or the indicator `[X ≠ 0]`. Both are functions of
  `σ⁺(X)`, and both are non-constant: `‖1₁‖ = 1 ≠ 0 = ‖0‖`.

The zero morphism does not just weaken the conjecture: it trivializes the notion. The meaningful
category is `𝐅⁺`. (Lean: `zero_isStarHom`, `natural_all_const`, `nonzero_not_natural_all`, and
`nonzero_natural_injective` for the contrast on `𝐅⁺`.)

## 3. The multiplicity lemma

**Lemma A.** Let `φ : Mₙ → Mₘ` be an injective `*`-homomorphism. There is an integer `k ≥ 1`
such that for every `X ∈ Pos(n)` and every `λ > 0`,

    mult_λ(φ(X)) = k · mult_λ(X).

The integer `k` does not depend on `X`. Consequently `σ⁺(φ(X)) = σ⁺(X)` and `ρ(φ(X)) = ρ(X)`.

*Proof.* The proof does not use the structure theorem.

1. *Projections.* If `p = p² = p†`, then `φ(p) = φ(p)² = φ(p)†`. If `pq = 0`, then
   `φ(p)φ(q) = 0`. So `φ` maps families of mutually orthogonal projections to families of
   mutually orthogonal projections. If `p ≠ 0`, then `φ(p) ≠ 0` by injectivity.
2. *All rank-one projections have images of the same rank.* Let `p = uu†` and `p' = u'u'†` with
   `u, u'` unit vectors, and let `w = u'u†`. Then `w†w = p` and `ww† = p'`, so
   `φ(p) = φ(w)†φ(w)` and `φ(p') = φ(w)φ(w)†`. Since `rank(A†A) = rank(AA†) = rank A`, we get
   `rank φ(p) = rank φ(p')`. Call this common value `k`. Then `k ≥ 1` because `φ(p)` is a
   nonzero projection.
3. *A projection of rank `r` goes to a projection of rank `rk`.* Write `P = p₁ + … + p_r` with
   the `pⱼ` mutually orthogonal of rank one. Then `φ(P) = Σ φ(pⱼ)` is a sum of `r` mutually
   orthogonal projections of rank `k` each. Its rank is its trace, `rk`.
4. *Spectral decomposition.* Write `X = Σ_{λ∈σ⁺(X)} λ P_λ` with the `P_λ` mutually orthogonal
   and `rank P_λ = mult_λ(X)`. Then `φ(X) = Σ λ φ(P_λ)`. By steps 1 and 3 the `φ(P_λ)` are
   mutually orthogonal projections of rank `k · mult_λ(X)`. Put `Q = 1_m − Σ φ(P_λ)`, another
   projection orthogonal to all of them. Then `φ(X) = Σ λ φ(P_λ) + 0·Q` is a spectral
   decomposition of `φ(X)` with distinct eigenvalues. So `φ(X)` has eigenvalue `λ` with
   multiplicity `k · mult_λ(X)`, eigenvalue `0` with multiplicity `rank Q`, and no other
   eigenvalue.

Multiplying every nonzero multiplicity by `k` keeps the support `σ⁺` and multiplies the gcd by
`k`, so `ρ` is unchanged. ∎

*Remark (consistency with the structure theorem).* Every injective `φ` is unitarily equivalent to
`X ↦ X ⊗ 1ₖ ⊕ 0_{m−kn}`. That `k` is the `k` of Lemma A, since `rank φ(1ₙ) = kn`. The generators
act on multiplicities as follows:

- unitary conjugation fixes all of them;
- `⊗1ₖ` multiplies all of them by `k`, including the multiplicity of `0`;
- `⊕0_z` fixes the nonzero ones and adds `z` to the multiplicity of `0`.

Lean proves this generator by generator, with multiplicities read as root multiplicities of the
characteristic polynomial: `mult_conj`, `mult_kron_one`, `mult_directSum`, `mult_standard`.

## 4. Main theorem on `𝐅⁺`

**Theorem 2.** Let `f = (f_n)` be any family `f_n : Pos(n) → S`. The following are equivalent.

1. `f` is natural along all injective `*`-homomorphisms.
2. There is a function `F` such that `f_n(X) = F(ρ(X))` for all `n` and all `X ∈ Pos(n)`.

Equivalently, the connected components of `Γ_{𝐅⁺}` are exactly the fibres of `ρ`. Any two
vertices in the same fibre are joined by a span `X ← D → Y` of length two.

*Proof of (2) ⇒ (1).* By Lemma A, `ρ(φ(X)) = ρ(X)` for every injective `φ`. ∎

*Proof of (1) ⇒ (2).* We show that if `ρ(X) = ρ(Y)` with `X ∈ Pos(n)` and `Y ∈ Pos(n')`, then
`f_n(X) = f_{n'}(Y)`. Then `F(ρ) := f_n(X)` for any `X` with `ρ(X) = ρ` is well defined.

*Case `ρ = ∅`*, so `X = 0_n` and `Y = 0_{n'}`. The unital map `ι_n : M₁ → Mₙ`, `c ↦ c·1ₙ`, is an
injective `*`-homomorphism with `ι_n(0) = 0_n`. Hence `f_n(0) = f_1(0) = f_{n'}(0)`.

*Case `ρ ≠ ∅`.* Write `ρ = {(λ₁, d₁), …, (λ_r, d_r)}` with `0 < λ₁ < … < λ_r` and
`gcd(d₁, …, d_r) = 1`. Put `d = d₁ + … + d_r` and define the **reduced representative**

    D = diag(λ₁·1_{d₁}, …, λ_r·1_{d_r}) ∈ Pos(d).

Since `ρ(X) = ρ`, `X` has multiplicities `mult_{λᵢ}(X) = g·dᵢ` for some `g ≥ 1`, and `z ≥ 0`
zeros, with `n = gd + z`. By the spectral theorem there is a unitary `U ∈ U(n)` with
`X = U Δ U†`, where

    Δ = diag(λ₁·1_{g d₁}, …, λ_r·1_{g d_r}, 0_z).

Index `ℂ^d ⊗ ℂ^g` by pairs `(i, a)` in lexicographic order. Then
`(A ⊗ 1_g)_{(i,a),(j,b)} = A_{ij} δ_{ab}`, so for diagonal `A = diag(a₁, …, a_d)`:

    diag(a₁, …, a_d) ⊗ 1_g = diag(a₁ (g times), a₂ (g times), …, a_d (g times)).

The diagonal of `D` lists `λ₁` `d₁` times, then `λ₂` `d₂` times, and so on. Hence `D ⊗ 1_g` lists
`λ₁` `g d₁` times, then `λ₂` `g d₂` times, and so on, and `D ⊗ 1_g ⊕ 0_z = Δ`. No permutation is
needed. (Lean: `diag_kron_one`, `diag_directSum`.) Therefore

    ψ_X : M_d → Mₙ,   ψ_X(A) = U (A ⊗ 1_g ⊕ 0_z) U†

is an injective `*`-homomorphism with `ψ_X(D) = X`. It is a composite of three injective
`*`-homomorphisms (Lean: `standard_isStarHom`, `standard_injective`). In the same way there is
`ψ_Y : M_d → M_{n'}` with `ψ_Y(D) = Y`. Naturality gives
`f_n(X) = f_d(D) = f_{n'}(Y)`. ∎

**Zeros do not matter.** `X` and `X ⊕ 0_z` are always in the same component, through the edge
`⊕0_z`. So whether `0` lies in the spectrum is invisible to every natural invariant. The
asymmetry noted in the question is real but harmless:

- `J ↦ J ⊕ 0` adds a zero eigenvalue;
- `J ↦ J ⊗ 1` adds none if `J` had none;
- unital maps exist only when `n | m`.

Only the nonzero part of the spectrum, up to a common scaling of multiplicities, survives.

## 5. The conjecture on `𝐅⁺`: (b) true, (a) false

**(b) holds.** Every function of `σ⁺(X)` is natural on `𝐅⁺`, because `σ⁺` is a function of `ρ`
(Theorem 2), or directly by Lemma A.

**(a) fails.** Take `X = diag(1,1,2)` and `Y = diag(1,2,2)` in `Pos(3)`.

- `σ⁺(X) = σ⁺(Y) = {1, 2}`.
- `ρ(X) = {1 ↦ 2, 2 ↦ 1}` and `ρ(Y) = {1 ↦ 1, 2 ↦ 2}`.

The invariant `m(X) = tr X / rank X`, the mean nonzero eigenvalue, is a function of `ρ`. It is
therefore natural on `𝐅⁺`, and it separates the two matrices:

    m(X) = 4/3 ≠ 5/3 = m(Y).

**No zigzag exists, and no choice of `⊗1ₖ` and permutations can produce one.** Every edge of
`Γ_{𝐅⁺}`, in either direction, multiplies all nonzero multiplicities by one common factor
(Lemma A). So the ratio `mult₁ / mult₂` is constant along every path. It is `2` for `X` and
`1/2` for `Y`. Concretely:

- *No common target.* `X ⊗ 1ₖ ⊕ 0` has multiplicities `(2k, k)` and `Y ⊗ 1_{k'} ⊕ 0` has
  `(k', 2k')`. Equality forces `2k = k'` and `k = 2k'`, so `k = 4k`, which contradicts `k ≥ 1`.
- *No common source.* A source `D` with multiplicities `(a, b)` would need `(ka, kb) = (2, 1)`
  and `(k'a, k'b) = (1, 2)`, hence `a = 2b` and `b = 2a`, so `a = 4a`, which contradicts
  `a ≥ 1`.

Lean has a fully formal version, with multiplicities as root multiplicities of the
characteristic polynomial:

- `X1_support`, `Y1_support`: same support `{1, 2}`.
- `Q_standard`: the invariant `Q(X) :⇔ mult₁(X) = 2·mult₂(X)` is preserved by every standard
  morphism `X ↦ U(X ⊗ 1ₖ ⊕ 0)U†` with `k ≥ 1`.
- `Q_X1` and `Q_Y1`: `Q` holds for `X₁` and fails for `Y₁`.

The test plan's own failure criterion ("a natural invariant that depends on eigenvalue
multiplicities") is met. `tr X / rank X` is such an invariant.

**Corrected statement for `𝐅⁺`.** The natural spectral invariants are exactly the functions of
the reduced nonzero spectrum `ρ(X)`. Equivalently, for `X ≠ 0` they are the functions of the
normalized nonzero spectral measure `μ_X`, with one extra value for `X = 0`. They are not just
the functions of the set `σ⁺(X)`.

## 6. Where the set conjecture is true: finite-dimensional C\*-algebras

**Theorem 3.** Let `𝐂⁺` have as objects all finite-dimensional C\*-algebras
`A = ⊕_j M_{n_j}` (finitely many nonzero summands), and as morphisms the injective
`*`-homomorphisms. For `a = (a_j) ∈ A₊` put `σ⁺(a) = ⋃_j σ⁺(a_j)`. Then a family
`f_A : A₊ → S` is natural along `𝐂⁺` iff `f_A(a) = F(σ⁺(a))` for some `F`.

*Proof.*

(⇐) Write `a = Σ_{λ∈σ⁺(a)} λ p_λ`, where `p_λ` is the spectral projection, taken componentwise.
The `p_λ` are nonzero and mutually orthogonal. For injective `φ : A → B`, the elements `φ(p_λ)`
are nonzero, mutually orthogonal projections, and `φ(a) = Σ λ φ(p_λ)`. In each summand `M_{m_l}`
of `B`, `λ` is an eigenvalue of `φ(a)_l` iff `φ(p_λ)_l ≠ 0`. Since `φ(p_λ) ≠ 0`, this happens
for at least one `l`. Hence `σ⁺(φ(a)) = σ⁺(a)`.

(⇒) Let `σ⁺(a) = {λ₁, …, λ_r} ≠ ∅` and `δ = (λ₁, …, λ_r) ∈ (ℂ^r)₊`, where `ℂ^r = M₁^{⊕r}`. The map
`ε_a : ℂ^r → A`, `eᵢ ↦ p_{λᵢ}`, is a `*`-homomorphism, injective because every `p_{λᵢ} ≠ 0`, and
`ε_a(δ) = a`. Two elements with the same `σ⁺` are both images of the same `δ`, so `f` agrees on
them. If `σ⁺(a) = ∅`, then `a = 0`, and `c ↦ c·1_A` from `ℂ` connects all zeros. ∎

What restores the set conjecture is the abelian objects `ℂ^r`. For example,
`(a, b) ↦ diag(a, a, b)` and `(a, b) ↦ diag(a, b, b)` are injective `ℂ² → M₃`, and the pair
`(1, 2)` maps to both `diag(1,1,2)` and `diag(1,2,2)`. Among full matrix algebras alone, no such
morphisms exist.

## 7. Examples

Running example: `X₀ = diag(1, 2) ∈ Pos(2)`. All witnesses below are injective morphisms, so each
failure is a failure on `𝐅⁺` and not only on `𝐅`.

| invariant | natural on `𝐅⁺`? | witness / reason | Lean |
|---|---|---|---|
| `‖X‖` (operator norm) | yes | `= max σ⁺(X)` (`max ∅ := 0`), a function of `σ⁺` | (Python) |
| spectral radius | yes | `= ‖X‖` on `Pos` | (Python) |
| `[X ≠ 0]` | yes (no on `𝐅`) | injectivity | `nonzero_natural_injective`, `nonzero_not_natural_all` |
| `tr X / rank X` | yes | `ρ`-function; separates `diag(1,1,2)` and `diag(1,2,2)` | `Q_*` (multiplicity form) |
| `tr X` | no | `⊗1₂`: `3 ↦ 6` | `trace_witness` |
| `det X` | no | `⊕0₁`: `2 ↦ 0`; also `⊗1₂`: `2 ↦ 4` | `det_witness_directSum`, `det_witness_kron` |
| `e₂(X)` | no | `⊗1₂`: `2 ↦ 13` (natural along `⊕0`: `embed_trace_e2`) | `e2_witness` |
| `rank X` | no | `⊗1₂`: `2 ↦ 4` (natural along `⊕0`) | `rank_witness` |
| purity `tr ω²`, `ω = X/tr X` | no | `⊗1₂`: `5/9 ↦ 5/18` | `purity_witness` |

**Correction to the requested witness for purity.** `⊕0` is **not** a witness for purity:
`tr(X ⊕ 0) = tr X` and `tr((X ⊕ 0)²) = tr X²`, so purity is natural along `⊕0`
(`trace_directSum`, `trace_sq_directSum`). The witness is `⊗1ₖ`, which divides purity by `k`.
The product `rank X · tr ω²` is natural.

More generally:

- `tr X / rank X`, `tr X^p / rank X`, `min σ⁺(X)` and `|σ⁺(X)|` are natural.
- `tr`, `e_k`, `det` and `rank` are homogeneous of positive degree in the multiplicities.
  So `⊗1₂` moves them whenever they are nonzero. (`det` is moved by both generators.)

## 8. What is verified, and what is not

**Lean** (`canonicalization/lean/CalChecks/NaturalInvariants.lean`, imports `Mathlib` and
`CalChecks.ClosureMn`). Type-checked with `lake env lean`. 47 theorems, each followed by
`#print axioms`, all reporting `[propext, Classical.choice, Quot.sound]`. No `sorry`, `admit`,
`native_decide` or new axioms. The theorems are:

- *Morphisms.*
  - `IsStarHom` (structure); `IsStarHom.map_zero`, `IsStarHom.comp`, `IsStarHom.posSemidef`.
  - `zero_isStarHom`, `kron_one_isStarHom`, `directSum_isStarHom` (reuses
    `ClosureMn.embed_star_hom`), `conj_isStarHom`, `reindex_isStarHom`.
  - `kron_one_injective`, `directSum_injective`, `conj_injective`.
  - `standard_isStarHom` and `standard_injective`, for `X ↦ U(X ⊗ 1ₖ ⊕ 0)U†`.
- *Collapse.* `natural_all_const`, `nonzero_not_natural_all`, `nonzero_natural_injective`.
  `Natural` is defined on `Fin n`-indexed matrices; `AllStarHom` and `InjStarHom` are the two
  morphism classes.
- *Multiplicities.*
  - `mult X c` is the multiplicity of `c` in `(charpoly X).roots`.
  - `charmatrix_kron_one`, `charpoly_kron_one` (`χ_{X⊗1ₖ} = χ_X^k`), `mult_kron_one`,
    `mult_directSum`, `mult_conj`, `mult_reindex`, `mult_standard`, `support_standard`.
- *Counterexample to (a).* `mult_diagonal`, `map_fin3`, `X1_psd`, `Y1_psd`, `mult_X1`,
  `mult_Y1`, `X1_support`, `Y1_support`, `Q_standard`, `Q_X1`, `Q_Y1`.
- *Zigzag (diagonal form).* `diag_kron_one`, `diag_directSum`, `zigzag_example`
  (`diag(1,2) ⊗ 1₂ = diag(1,1,2,2)`).
- *Witnesses.* `X0_psd`, `trace_witness`, `det_witness_directSum`, `det_witness_kron`,
  `e2_witness`, `rank_witness`, `purity_witness`, `trace_directSum`, `trace_sq_directSum`.

**Python** (`canonicalization/python/check_natural_invariants.py`): exact arithmetic over ℚ(i)
using sympy `DomainMatrix`. Eigenvalues come from factoring the exact rational characteristic
polynomial. Result: **PASS 564, FAIL 0**, exit code 0. It checks:

- Exactness of the inputs: Cayley-transform unitaries times permutation-phase matrices are
  exactly unitary.
- `φ = V(· ⊗ 1ₖ ⊕ 0)V†` is a `*`-homomorphism on random inputs.
- On 38 random morphism/input pairs: preservation of `σ⁺`, of the operator norm and of
  `tr/rank`, and scaling of nonzero multiplicities by `k`.
- All the witnesses, including after random unitary dressing.
- The `{1,1,2}` / `{1,2,2}` separation, with a bounded exhaustive search for a common target or
  source (none found).
- The explicit spans `ψ(D) = X`.
- The zero-map collapse.

Two mutants were run as a sanity check: replacing `V†` by `Vᵀ`, and dropping the factor `k`.
Both are detected.

**Not formalized in Lean (proved on paper above only):**

1. Lemma A for an arbitrary injective `*`-homomorphism. Lean proves the multiplicity scaling only
   for the standard form `U(X ⊗ 1ₖ ⊕ 0)U†`. The structure theorem, which reduces every injective
   `φ` to that form, is not formalized. The paper proof of Lemma A in §3 does not need it.
2. That `charpoly` root multiplicities equal eigenvalue multiplicities for Hermitian matrices.
   This is standard; Lean's statements are phrased via `charpoly` throughout.
3. The general (1) ⇒ (2) direction of Theorem 2. Lean has the diagonal form of the span and the
   fact that the standard map is an injective `*`-homomorphism. It does not have the
   spectral-theorem step that brings an arbitrary `X` to the grouped diagonal `Δ`.
4. Theorem 3 (finite-dimensional C\*-algebras).
5. Naturality of the operator norm and spectral radius. Lean has the `σ⁺`-preservation for
   standard morphisms (`support_standard`), from which it follows, but no theorem about a matrix
   norm. The Python script checks the norm exactly on samples.

The Python checks are exact but sampled. They support the theorems; they do not prove them.
