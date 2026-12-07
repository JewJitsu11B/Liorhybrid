# Category edition: claim inventory for Lean

Source: `../FieldTheoretic_SelfAttention_Born_Lorentz_Killing_Category.pdf`
(plain text: `category_edition_text.txt`). Every mathematical claim of the Category
edition is listed here. A claim is done only when a Lean theorem with no `sorry`
proves it in `lean/CalChecks/Category/<Module>.lean`. Where an existing theorem already
proves it, the module re-exports it under the Category name (no second proof) and cites
the original.

Conventions: `M2 = Matrix (Fin 2) (Fin 2) ℂ`, `S = SL(2,ℂ)`, `U2 = unitaryGroup`,
`Herm` = Hermitian 2×2, `adj` = `Matrix.adjugate`, `⟨X,Y⟩ := ½ Re tr(X adj Y)`,
`H³ := {u ∈ Herm | det u = 1, tr u > 0}`. Existing definitions live in
`CalChecks/Basic.lean`, `Naturality.lean` (GL2, SL2, U2, action functors),
`Clifford.lean` / `CliffordNative.lean` (Cl3, cliffordEquiv, Ips, cconj, N).

Status key, filled in by the agents: `PROVED <file:theorem>`, `EXISTING <theorem>`,
`CITED` (standard result outside scope, with the reason), `CORRECTED` (the printed claim
is false; Lean proves the corrected form and the counterexample).

## M1 Carrier and closure: universal property

- C1.1 Every ℝ-linear `f : M2 → M2` with Hermitian values and `f (G*J*Uᴴ) = G * f J * Gᴴ`
  for all `G ∈ S`, `U ∈ U2` is zero. (`Hom_{Rep(K)}(V, Herm) = 0`.)
- C1.2 Every symmetric ℝ-bilinear `B : M2 → M2 → M2` with Hermitian values and
  `B (G J Uᴴ) (G K Uᴴ) = G (B J K) Gᴴ` is `λ • ½(J Kᴴ + K Jᴴ)` for a real `λ`.
  (`Hom_{Rep(K)}(Sym² V, Herm) = ℝ·c`.)
- C1.3 For ALL `J K : M2` (rank one and zero included): `J Jᴴ = K Kᴴ ↔ ∃ U ∈ U2, K = J U`.
  (Polar decomposition; essential uniqueness of purification.)
- C1.4 Range of `c J = J Jᴴ` is exactly the positive semidefinite Hermitian matrices.
- C1.5 Coequalizer: `c` is the coequalizer in `Type` of `act, pr : U2 × M2 ⇉ M2`
  onto its range (state with Mathlib `Cofork`/`IsColimit`, or as: every
  `f : M2 → T` with `f (J U) = f J` factors uniquely through `c`).
- C1.6 Over the open cone the right action is free: `J` invertible, `J U = J` → `U = 1`.
- C1.7 Naturality square `c (G J) = G c(J) Gᴴ` for all `G ∈ GL2` (EXISTING: closureNat).
- C1.8 (stretch) `c` is continuous and the induced map `M2 ⧸ U2 → Herm⁺` is a homeomorphism.

## M2 Observer, Minkowski form, Klein model, Born in the slice

- C2.1 `⟨X,Y⟩ = ½ tr(X adj Y)` is real and symmetric on Herm, and `⟨X,X⟩ = det X`.
- C2.2 Contragredient: `adj (G X Gᴴ) = (Gᴴ)⁻¹ (adj X) G⁻¹` for `G ∈ S`;
  hence `⟨G X Gᴴ, G Y Gᴴ⟩ = ⟨X,Y⟩`.
- C2.3 Musical iso `♭ : Herm → Herm*`, `X ↦ ⟨X,-⟩`, is an ℝ-linear equivalence (nondegenerate).
- C2.4 `S` acts transitively on `H³` by congruence (`u = G Gᴴ`); stabilizer of `1` is `SU(2)`.
- C2.5 Born in the slice: `born u X := ⟨X,u⟩`; natural on pairs:
  `born (G u Gᴴ) (G X Gᴴ) = born u X` for `G ∈ S`; at `u = 1` it is `½ tr X`;
  not natural in `X` alone (a boost changes it).
- C2.6 Effects: `tr((G⁻ᴴ E G⁻¹)(G X Gᴴ)) = tr(E X)`; the contragredient keeps `Σ Eₙ = 1`
  iff `G` is unitary (G ∈ GL2).
- C2.7 Definition 1, CORRECTED: (a) ℝ-linear functionals separate points of Herm
  (in Vect); (b) the only ℝ-linear `φ : Herm → ℝ` with `φ (G X Gᴴ) = φ X` for all `G ∈ S` is 0
  (`Hom_{Rep(S)}(Herm, ℝ) = 0`, so the printed "in Rep_R(S)" separation claim is false).
- C2.8 Klein model: for `X` with `det X > 0`, `tr X > 0`, `X/√det X ∈ H³`; the map
  (open future cone)/ℝ>0 → H³ is a bijection; `ϱ̂` is dilation invariant;
  null rays: PSD `X ≠ 0` with `det X = 0` iff `X = v vᴴ` with `v ≠ 0` (boundary = CP¹).
- C2.9 Distance: for `u, w ∈ H³`, `⟨u,w⟩ ≥ 1`, with equality iff `u = w`; `S`-invariant.
  Define `cosh d = ⟨u,w⟩`.
- C2.10 Purity in H³: with `X = t·1 + x·σ`, `X̂ = X/√det X`, `⟨X̂,1⟩ = γ = 1/√(1-v²)`,
  `v = |x|/t`; `v = tanh d`; `1 - tr ϱ̂² = ½ sech² d`.
- C2.11 Concurrence relative to an observer: `C_u X := √det X / ⟨X,u⟩ = sech d([X],u)`;
  natural on pairs; at `u = 1` and `X = J Jᴴ` equals `2|det J| / tr(J Jᴴ)`.
- C2.12 Boosts along a geodesic: `d(1, B_η B_ηᴴ) = |η|` for `B_η = diag(e^{η/2}, e^{-η/2})`;
  collinear rapidities add (EXISTING: boost_adds_rapidity).
- C2.13 Real channels land on the observer ray (EXISTING: born_real_channels);
  purity iff `det J = 0` (EXISTING); `J/2` dagger idempotent `p = pᴴ = p²` (EXISTING: uniq_projector).
- C2.14 Clifford form of C2.1: `½ tr(X adj Y)` transported by `cliffordEquiv` is `⟨X Ȳ⟩₀`
  (scalar part of `X * cconj Y`) on paravectors.

## M3 Galois: the dictionary has two choices

- C3.1 Every ℝ-algebra isomorphism `φ : Cl3 ≃ₐ[ℝ] M2` sends the pseudoscalar `Ips` to `i•1`
  or `-i•1`.
- C3.2 Entrywise complex conjugation is an ℝ-algebra automorphism of M2; composing it
  with `cliffordEquiv` gives a second isomorphism, sending `Ips` to the other sign.
- C3.3 Under entrywise conjugation: `det J ↦ conj (det J)`; complex Killing form
  `tr(ad_A ad_B) ↦ conj`; but `Re tr`, `|det J|`, `det` on Herm, `v`, `C`, the real Killing
  form `Re tr(AB)` are preserved.
- C3.4 Counterexample showing the Matrix/Clifford "invariance of the invariant" claim
  (each isomorphism carries det and κ to themselves) is false for the complex readouts:
  an explicit `J` with `conj (det J) ≠ det J`.
- C3.5 (stretch) Every ℝ-algebra automorphism of M2 that fixes `i•1` is ℂ-linear
  (and hence inner, Skolem–Noether: CITED).
- C3.6 Tensor products: `ℂ ⊗[ℝ] ℂ` is not a field (has a nontrivial idempotent or zero
  divisor), so `M2 ⊗[ℝ] M2 ≇ M2 ⊗[ℂ] M2 = M4(ℂ)`: the Clifford composition row needs `⊗_Z`.

## M4 Monoidal structure and CPM

- C4.1 `c (J ⊗ₖ K) = c J ⊗ₖ c K` (EXISTING: closure_kronecker).
- C4.2 `tr (X ⊗ₖ Y) = tr X * tr Y`; `det (X ⊗ₖ Y) = (det X)^2 * (det Y)^2` for 2×2.
- C4.3 Map–state duality and discard: `Tr₂ |J⟩⟩⟨⟨J| = J Jᴴ` (EXISTING: closure_partial_trace).
- C4.4 Causality axiom: for every `ρ` on `ℂ²⊗ℂ²` and unitary `U`,
  `Tr₂ ((1 ⊗ U) ρ (1 ⊗ U)ᴴ) = Tr₂ ρ`.
- C4.5 Schmidt weights are the roots; Born and Lorentz are `e₁, e₂` (EXISTING: schmidt_sum_prod).
- C4.6 Local unitaries fix C; a boost on the row factor moves it (EXISTING: conc_*_unitary).

## M5 Generator slice, wedge, three-way

- C5.1 `w U V := ¼(U adj V - V adj U)` is alternating, traceless, and equivariant:
  `w (G U Gᴴ) (G V Gᴴ) = G (w U V) G⁻¹` for `G ∈ S`.
- C5.2 The induced linear map `Λ²_ℝ Herm → sl(2,ℂ)_ℝ` (traceless M2 over ℝ, dim 6) is bijective.
- C5.3 `-det (Gram U V) = ¼ κ(w U V, w U V)` (EXISTING or PROVE; check W1–W4).
- C5.4 SU(2)-invariant real quadratic forms on Herm (under conjugation) form a 2-dimensional
  space spanned by `t²` and `|x|²`.
- C5.5 Slice form for any observer `u ∈ H³`: `det X = ⟨X,u⟩² - |X_⊥u|²` with
  `X_⊥u = X - ⟨X,u⟩ u` and `|X_⊥u|² := -⟨X_⊥u, X_⊥u⟩ ≥ 0`.
- C5.6 det∘(i·) = −det (EXISTING: det_I_smul); κ kills the centre (EXISTING);
  `Hom_{SU2}(Sym² 3, 1)` one-dimensional (EXISTING: invariant_form_unique);
  real Killing form signature (3,3) and Ad-invariant (EXISTING: killingForm_real*).

## M6 Gauge, holonomy as a functor

- C6.1 For a quiver with phases `A : edges → ℝ`, holonomy is a functor
  `Paths Q ⥤ SingleObj (Circle)` (or into `SingleObj` of unit complex numbers).
- C6.2 A gauge change `θ : vertices → ℝ`, `A' e = A e + θ (tgt e) - θ (src e)`, gives a
  natural isomorphism `hol_A ≅ hol_A'` with components `exp(iθ)`.
- C6.3 On loops `hol_A = hol_A'` (abelian: conjugation acts trivially; class function).
- C6.4 Flux tube: holonomy factors through winding number via the character
  `m ↦ exp(i m Φ)`, a group hom `ℤ → U(1)` (EXISTING flux_* for the integral; prove the
  character is a hom and the factorization).
- C6.5 Dilations: `c (λ J) = |λ|² c J`, `tr` degree 1, `det` degree 2, `C` degree 0
  (EXISTING: conc_flux_blind, born_flux, lorentz_flux).

## M7 Bell and compact structure

- C7.1 Port from `LiorUnitTesting/lean/bell-lorentz-invariant` (Lean 4.14) to 4.35:
  `eps_sl2_invariant`, `eps_unique_invariant`, `bell_joint_closure`, `correlation_neg_dot`.
  Deduplicate against existing `bell_correlation`.
- C7.2 `ε` makes ℂ² self-dual in Rep(S): `ε G ε⁻¹ = (Gᵀ)⁻¹` for `G ∈ S`.
- C7.3 Local bound for mixtures: for any finite set of hidden variables with probability
  weights and ±1 answer sheets, `|S| ≤ 2` (extends EXISTING chsh_local).
- C7.4 Tsirelson attained (EXISTING: chsh_tsirelson); marginals are ½·1 (EXISTING: bell_marginal_*).

## M8 Necessity chain, causal order, kernel

- C8.1 `I^α` on characters `e^{sτ}` multiplies by `s^{-α}` (EXISTING: frac_integral_exp);
  `α ↦ s^{-α}` is a monoid hom `(ℝ≥0,+) → (ℂ,·)` with `I^0 = id`: a functor `B(ℝ≥0,+) ⥤ B End`.
- C8.2 Causal order on ℝ⁴ via Herm: `x ≤ y ↔ y - x` future causal (`det ≥ 0`, `tr ≥ 0`)
  is a partial order (reflexive, antisymmetric, transitive: the future cone is a convex cone);
  preserved by `S`-congruence and translations. `J⁻(x)` is `Over x`.
- C8.3 Spinor kernel `{±1}` (EXISTING: spinor_kernel). Surjectivity `S → SO⁺(1,3)`: CITED.
- C8.4 Zeeman's theorem: CITED. Weighted colimit reading of the integral: reading only.
