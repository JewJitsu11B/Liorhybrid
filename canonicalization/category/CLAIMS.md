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
  - **Status: PROVED** — `lean/CalChecks/Category/Closure.lean`: `cat_hom_V_herm_zero`.
    Note: Checked: every R-linear f : M2 -> M2 that satisfies f(G J U^H) = G f(J) G^H for all G in SL2, U in U2 is 0. Hermitian values are not assumed, so this is stronger than printed. The proof uses U = -1.
- C1.2 Every symmetric ℝ-bilinear `B : M2 → M2 → M2` with Hermitian values and
  `B (G J Uᴴ) (G K Uᴴ) = G (B J K) Gᴴ` is `λ • ½(J Kᴴ + K Jᴴ)` for a real `λ`.
  (`Hom_{Rep(K)}(Sym² V, Herm) = ℝ·c`.)
  - **Status: PROVED** — `lean/CalChecks/Category/Closure.lean`: `cat_sym2_hom_herm`, `cat_sym2_closure_equivariant`, `closureBil`.
    Note: Checked. Forward direction: every symmetric, Hermitian-valued, SL2 x U2-equivariant R-bilinear B equals l * 1/2(J K^H + K J^H), for all J and K. Converse: every real multiple of that form satisfies all three hypotheses. So the space is exactly R*c.
- C1.3 For ALL `J K : M2` (rank one and zero included): `J Jᴴ = K Kᴴ ↔ ∃ U ∈ U2, K = J U`.
  (Polar decomposition; essential uniqueness of purification.)
  - **Status: PROVED** — `lean/CalChecks/Category/Closure.lean`: `cat_closure_fibre`.
    Note: Checked: for all J, K in M2 (no rank assumption), J J^H = K K^H iff there is U in U2 with K = J U. Proved via an explicit normal form.
- C1.4 Range of `c J = J Jᴴ` is exactly the positive semidefinite Hermitian matrices.
  - **Status: PROVED** — `lean/CalChecks/Category/Closure.lean`: `cat_closure_range`, `closurePos_surjective`.
    Note: Checked: Set.range (J -> J J^H) = {P | P.PosSemidef}.
- C1.5 Coequalizer: `c` is the coequalizer in `Type` of `act, pr : U2 × M2 ⇉ M2`
  onto its range (state with Mathlib `Cofork`/`IsColimit`, or as: every
  `f : M2 → T` with `f (J U) = f J` factors uniquely through `c`).
  - **Status: PROVED** — `lean/CalChecks/Category/Closure.lean`: `cat_closure_universal`, `cat_closure_isCoequalizer`, `cat_closure_isCoequalizer_top`, `cat_closure_coequalizes`.
    Note: The elementwise unique factorisation and the Type IsColimit were already there. Added cat_closure_isCoequalizer_top, the IsColimit in TopCat, to match the paper's 'coequalizer in [BS, Top]'.
- C1.6 Over the open cone the right action is free: `J` invertible, `J U = J` → `U = 1`.
  - **Status: PROVED** — `lean/CalChecks/Category/Closure.lean`: `cat_right_action_free`, `cat_right_action_free_U2`.
    Note: Checked: if det J != 0 and J U = J, then U = 1. Proved for any matrix U and for U in U2.
- C1.7 Naturality square `c (G J) = G c(J) Gᴴ` for all `G ∈ GL2` (EXISTING: closureNat).
  - **Status: EXISTING** — `lean/CalChecks/Category/Closure.lean`: `cat_closure_natural`, `catClosureNat`, `cat_closure_natural_matrix`.
    Note: Checked: these are re-exports of CalChecks.closure_smul and CalChecks.closureNat (Naturality.lean) and CalChecks.born_left_congruence (Basic.lean), with the same statements, for all G in GL2.
- C1.8 (stretch) `c` is continuous and the induced map `M2 ⧸ U2 → Herm⁺` is a homeomorphism.
  - **Status: PROVED** — `lean/CalChecks/Category/Closure.lean`: `cat_closure_continuous`, `closurePos_isProperMap`, `cat_orbit_isHomeomorph`, `cat_orbit_homeomorph`.
    Note: Checked. c is continuous and proper, hence a quotient map. The induced map from the orbit space M2/U2 (quotient topology) to the PSD cone (subtype topology) is a homeomorphism.

## M2 Observer, Minkowski form, Klein model, Born in the slice

- C2.1 `⟨X,Y⟩ = ½ tr(X adj Y)` is real and symmetric on Herm, and `⟨X,X⟩ = det X`.
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_minkC_real`, `cat_mink_symm`, `cat_mink_self`, `mink_herm`.
    Note: Checked: the value is real on Herm and the form is symmetric on all of M2. ⟨X,X⟩ = det X on Herm. Coordinate form is t t' - x·x'.
- C2.2 Contragredient: `adj (G X Gᴴ) = (Gᴴ)⁻¹ (adj X) G⁻¹` for `G ∈ S`;
  hence `⟨G X Gᴴ, G Y Gᴴ⟩ = ⟨X,Y⟩`.
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_adj_contragredient`, `cat_minkC_invariant`, `cat_mink_invariant`.
    Note: Checked: holds for every G : SL2 and all X, Y.
- C2.3 Musical iso `♭ : Herm → Herm*`, `X ↦ ⟨X,-⟩`, is an ℝ-linear equivalence (nondegenerate).
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_mink_nondegenerate`, `flatEquiv`, `cat_flatEquiv_apply`.
    Note: Checked: ♭ is a genuine LinearEquiv Herm ≃ Herm*, and ♭ X Y = ⟨X,Y⟩ holds by rfl.
- C2.4 `S` acts transitively on `H³` by congruence (`u = G Gᴴ`); stabilizer of `1` is `SU(2)`.
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `H3_eq_mul_conjTranspose`, `congr_mem_H3`, `cat_H3_orbit`, `cat_H3_transitive`, `cat_H3_stabilizer`.
    Note: Checked: it is a real MulAction, and IsPretransitive is proved. The stabilizer of 1 is exactly specialUnitaryGroup.
- C2.5 Born in the slice: `born u X := ⟨X,u⟩`; natural on pairs:
  `born (G u Gᴴ) (G X Gᴴ) = born u X` for `G ∈ S`; at `u = 1` it is `½ tr X`;
  not natural in `X` alone (a boost changes it).
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_born_natural`, `cat_born_one`, `cat_born_one_herm`, `cat_born_not_natural_state`.
    Note: Checked: naturality on pairs holds for all of SL2 and born 1 X = ½ Re tr X. Non-naturality in X alone is proved for every observer.
- C2.6 Effects: `tr((G⁻ᴴ E G⁻¹)(G X Gᴴ)) = tr(E X)`; the contragredient keeps `Σ Eₙ = 1`
  iff `G` is unitary (G ∈ GL2).
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_effect_pairing`, `cat_effect_sum_iff_unitary`.
    Note: Checked: the re-exports of povm_pairing / povm_sum / povm_sum_survives_iff are faithful. The iff covers every G in GL2 and every finite POVM.
- C2.7 Definition 1, CORRECTED: (a) ℝ-linear functionals separate points of Herm
  (in Vect); (b) the only ℝ-linear `φ : Herm → ℝ` with `φ (G X Gᴴ) = φ X` for all `G ∈ S` is 0
  (`Hom_{Rep(S)}(Herm, ℝ) = 0`, so the printed "in Rep_R(S)" separation claim is false).
  - **Status: CORRECTED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_def1_separates`, `cat_def1_invariant_zero`, `cat_def1_printed_false`.
    Note: Checked: (a) separation in Vect; (b) the only SL2-invariant ℝ-linear functional on Herm is 0; and a counterexample to the printed Rep_ℝ(S) separation claim.
- C2.8 Klein model: for `X` with `det X > 0`, `tr X > 0`, `X/√det X ∈ H³`; the map
  (open future cone)/ℝ>0 → H³ is a bijection; `ϱ̂` is dilation invariant;
  null rays: PSD `X ≠ 0` with `det X = 0` iff `X = v vᴴ` with `v ≠ 0` (boundary = CP¹).
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_klein_mem`, `cat_klein_dilation`, `cat_rhohat_dilation`, `cat_klein_eq_iff`, `cat_klein_H3`, `cat_kleinQ_bijective`, `kleinEquiv`, `cat_null_ray`, `cat_null_ray_CP1`.
    Note: Checked: Equiv (open cone)/ℝ>0 ≃ H³. Dilation invariance holds for both klein and rhohat. Null rays are exactly v v† with v ≠ 0, and two null rays coincide iff they define the same point of CP¹.
- C2.9 Distance: for `u, w ∈ H³`, `⟨u,w⟩ ≥ 1`, with equality iff `u = w`; `S`-invariant.
  Define `cosh d = ⟨u,w⟩`.
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `hyp_ineq`, `cat_mink_H3_ge_one`, `cat_mink_H3_eq_one_iff`, `dH`, `cat_cosh_dH`, `cat_dH_nonneg`, `cat_dH_eq_zero_iff`, `cat_dH_symm`, `cat_dH_invariant`.
    Note: Checked: ⟨u,w⟩ ≥ 1 with equality iff u = w. cosh dH = ⟨u,w⟩, and dH is SL2-invariant. The triangle inequality is not claimed.
- C2.10 Purity in H³: with `X = t·1 + x·σ`, `X̂ = X/√det X`, `⟨X̂,1⟩ = γ = 1/√(1-v²)`,
  `v = |x|/t`; `v = tanh d`; `1 - tr ϱ̂² = ½ sech² d`.
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_purity_gamma`, `cat_purity_tanh`, `cat_purity_sech`.
    Note: Checked against hand computation. Holds for every X = t + x·σ in the open cone. (The coordinate speed is `velCoord`, renamed from `vel` to avoid a clash with Galois.vel.)
- C2.11 Concurrence relative to an observer: `C_u X := √det X / ⟨X,u⟩ = sech d([X],u)`;
  natural on pairs; at `u = 1` and `X = J Jᴴ` equals `2|det J| / tr(J Jᴴ)`.
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_concU_sech`, `cat_concU_natural`, `cat_concU_closure`.
    Note: Checked: C_u X = sech d holds for every u in H³ and every X in the cone. Naturality holds for all of SL2. The closure formula holds for all J, including singular J; it is definitionally Edge.conc.
- C2.12 Boosts along a geodesic: `d(1, B_η B_ηᴴ) = |η|` for `B_η = diag(e^{η/2}, e^{-η/2})`;
  collinear rapidities add (EXISTING: boost_adds_rapidity).
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_boost_distance`, `cat_boost_distance_add`, `cat_boost_adds_rapidity`.
    Note: Checked: d(1, B_η B_η†) = |η| and the additivity of rapidities. The re-export of Ent.boost_adds_rapidity is definitionally the same statement.
- C2.13 Real channels land on the observer ray (EXISTING: born_real_channels);
  purity iff `det J = 0` (EXISTING); `J/2` dagger idempotent `p = pᴴ = p²` (EXISTING: uniq_projector).
  - **Status: EXISTING** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_born_real_channels`, `cat_real_channels_observer`, `cat_real_channels_dagger_adj`, `cat_pure_iff_det`, `cat_born_singular_iff`, `cat_dagger_projector`, `cat_dagger_projector_boundary`.
    Note: The re-exports are faithful. Reviewer added cat_dagger_projector_boundary: p = ½(1 ± R) is PSD, nonzero and has det 0, i.e. a point of ∂H³ as the paper states. Reviewer also added cat_real_channels_dagger_adj (J† = adj J on real channels).
- C2.14 Clifford form of C2.1: `½ tr(X adj Y)` transported by `cliffordEquiv` is `⟨X Ȳ⟩₀`
  (scalar part of `X * cconj Y`) on paravectors.
  - **Status: PROVED** — `lean/CalChecks/Category/Hyperbolic.lean`: `cat_mink_clifford`, `cat_mink_clifford_pre`.
    Note: Checked: holds for all X, Y in Cl3 (stronger than paravectors only), with the paravector coordinate form as well.

## M3 Galois: the dictionary has two choices

- C3.1 Every ℝ-algebra isomorphism `φ : Cl3 ≃ₐ[ℝ] M2` sends the pseudoscalar `Ips` to `i•1`
  or `-i•1`.
  - **Status: PROVED** — `lean/CalChecks/Category/Galois.lean`: `cat_iso_Ips`, `M2_scalar_of_central`, `smul_one_sq_neg_one`.
    Note: Verified: holds for every φ : Cl3 ≃ₐ[ℝ] M2. φ Ips is central because φ is surjective and Ips is central, so it is a scalar; its square is -1, so the scalar is ±i.
- C3.2 Entrywise complex conjugation is an ℝ-algebra automorphism of M2; composing it
  with `cliffordEquiv` gives a second isomorphism, sending `Ips` to the other sign.
  - **Status: PROVED** — `lean/CalChecks/Category/Galois.lean`: `conjM2`, `conjM2_I`, `conjM2_conjM2`, `cliffordEquiv'`, `cat_second_iso`.
    Note: Verified: conjM2 = Complex.conjAe.mapMatrix is an honest ℝ-algebra automorphism. cliffordEquiv' sends Ips to -i•1 and differs from cliffordEquiv.
- C3.3 Under entrywise conjugation: `det J ↦ conj (det J)`; complex Killing form
  `tr(ad_A ad_B) ↦ conj`; but `Re tr`, `|det J|`, `det` on Herm, `v`, `C`, the real Killing
  form `Re tr(AB)` are preserved.
  - **Status: CORRECTED** — `lean/CalChecks/Category/Galois.lean`: `cat_conj_det`, `cat_conj_killingC`, `cat_conj_retr`, `cat_conj_normdet`, `cat_conj_det_herm`, `cat_conj_conc`, `vel_eq`, `cat_conj_vel`, `cat_conj_retr_mul`, `cat_conj_killingR`, `cat_aut_trace_det`, `cat_aut_real_readouts`, `cat_conc_not_aut_invariant`, `cat_vel_not_aut_invariant`.
    Note: Every item in CLAIMS.md C3.3 is proved for entrywise conjugation. The paper goes further and says the real readouts are carried to themselves by every isomorphism. The new cat_aut_real_readouts proves this for every ℝ-automorphism, for Re tr, |det|, tr and det on Herm, and the real Killing form. For v and C this part is false: they depend on the dagger, and the inner automorphism by diag(2,1) changes both (cat_conc_not_aut_invariant, cat_vel_not_aut_invariant). They are invariant under conjugation only, and are natural only for *-isomorphisms.
- C3.4 Counterexample showing the Matrix/Clifford "invariance of the invariant" claim
  (each isomorphism carries det and κ to themselves) is false for the complex readouts:
  an explicit `J` with `conj (det J) ≠ det J`.
  - **Status: CORRECTED** — `lean/CalChecks/Category/Galois.lean`: `Jcex`, `cat_conj_det_ne`, `cat_dict_det_ne`, `cat_conj_killingC_ne`.
    Note: Verified: J = diag(i,1) has conj(det J) ≠ det J. The two dictionaries give different det values on the same Clifford element, and the complex Killing form changes too. The positive corrected form is cat_aut_trace_det: every automorphism either preserves the complex readouts or conjugates them.
- C3.5 (stretch) Every ℝ-algebra automorphism of M2 that fixes `i•1` is ℂ-linear
  (and hence inner, Skolem–Noether: CITED).
  - **Status: PROVED** — `lean/CalChecks/Category/Galois.lean`: `cat_fix_I_clinear`, `toCAlgEquiv`, `cat_skolem_noether`, `cat_fix_I_inner`, `cat_two_choices`, `cat_two_choices_exclusive`, `cat_aut_classify`.
    Note: Verified, including Skolem–Noether for M2(ℂ), which is proved directly: the conclusion gives an invertible G with ψ M * G = G * M, which is not vacuous. The reviewer added the exclusivity of the two classes and the classification of all real automorphisms of M2 (inner, or inner after conjugation).
- C3.6 Tensor products: `ℂ ⊗[ℝ] ℂ` is not a field (has a nontrivial idempotent or zero
  divisor), so `M2 ⊗[ℝ] M2 ≇ M2 ⊗[ℂ] M2 = M4(ℂ)`: the Clifford composition row needs `⊗_Z`.
  - **Status: PROVED** — `lean/CalChecks/Category/Galois.lean`: `tensor_CC_mul_eq_zero`, `tensor_CC_add_ne_zero`, `tensor_CC_sub_ne_zero`, `cat_tensor_CC_not_field`, `finrank_M2_tensor_R`, `finrank_M4`, `cat_tensor_C`, `cat_tensor_R_ne_C`.
    Note: Verified: ℂ⊗ℝℂ has explicit zero divisors, both factors are shown nonzero, so it is neither a field nor a domain. dim_ℝ(M2⊗ℝM2) = 64 but dim_ℝ M4(ℂ) = 32, so there is no ℝ-linear or ℝ-algebra isomorphism. M2⊗ℂM2 ≅ M4(ℂ) comes from kroneckerAlgEquiv.

## M4 Monoidal structure and CPM

- C4.1 `c (J ⊗ₖ K) = c J ⊗ₖ c K` (EXISTING: closure_kronecker).
  - **Status: EXISTING** — `lean/CalChecks/Category/Monoidal.lean`: `cat_closure_kronecker`, `cat_closure_unit`, `cat_closure_kronecker_general`.
    Note: cat_closure_kronecker is exactly Ent.closure_kronecker (2x2). The reviewer added cat_closure_kronecker_general for carriers of any rectangular shape. The unit law c(1)=1 holds in every dimension.
- C4.2 `tr (X ⊗ₖ Y) = tr X * tr Y`; `det (X ⊗ₖ Y) = (det X)^2 * (det Y)^2` for 2×2.
  - **Status: PROVED** — `lean/CalChecks/Category/Monoidal.lean`: `cat_trace_kronecker`, `cat_det_kronecker`, `cat_det_kronecker_not_mul`.
    Note: tr(X⊗Y) = trX·trY for all 2x2 X, Y (Mathlib trace_kronecker). det(X⊗Y) = detX²·detY² for all 2x2 X, Y. With X = 2·1 and Y = 1 this gives 16 ≠ 4, so det is not multiplicative on ⊗.
- C4.3 Map–state duality and discard: `Tr₂ |J⟩⟩⟨⟨J| = J Jᴴ` (EXISTING: closure_partial_trace).
  - **Status: PROVED** — `lean/CalChecks/Category/Monoidal.lean`: `cat_cup_vec`, `cat_discard_vec`, `cat_closure_partial_trace`, `cat_discard_trace`, `cat_vec_right_mul_rect`, `cat_closure_gauge_via_causality`.
    Note: vecJ, cup and ptr2 are standard, not rigged. |J⟩⟩ = (J⊗1)|∪⟩. Tr₂|J⟩⟩⟨⟨J| = J J† for every rectangular J. The entrywise form re-exports Ent.closure_partial_trace exactly. The new CPM proof gives c(JU) = c(J) for every J and every unitary U, derived from causality.
- C4.4 Causality axiom: for every `ρ` on `ℂ²⊗ℂ²` and unitary `U`,
  `Tr₂ ((1 ⊗ U) ρ (1 ⊗ U)ᴴ) = Tr₂ ρ`.
  - **Status: PROVED** — `lean/CalChecks/Category/Monoidal.lean`: `cat_causality`, `cat_causality_qubit`, `cat_vec_right_mul`, `cat_causality_not_general`, `cat_closure_gauge_via_causality`.
    Note: For every ρ on ℂᵐ⊗ℂⁿ and every U in unitaryGroup, Tr₂((1⊗U)ρ(1⊗U)†) = Tr₂ρ. The printed ℂ²⊗ℂ² case holds for every U : U(2). A counterexample with U = 2·1 shows unitarity is needed. The right-U(2) action is now formally linked to causality.
- C4.5 Schmidt weights are the roots; Born and Lorentz are `e₁, e₂` (EXISTING: schmidt_sum_prod).
  - **Status: PROVED** — `lean/CalChecks/Category/Monoidal.lean`: `cat_schmidt_sum_prod`, `cat_schmidt_roots`, `cat_closure_herm_pos`, `cat_schmidt_eigen`.
    Note: Exact re-export of schmidt_sum_prod: tr = e1, det = e2. det(ϱ̂ - λ) = (λ - p₊)(λ - p₋) for all λ. The reviewer showed the herm/t ≠ 0 hypotheses hold for every J ≠ 0 (t > 0), and that p± are genuine eigenvalues with nonzero eigenvectors.
- C4.6 Local unitaries fix C; a boost on the row factor moves it (EXISTING: conc_*_unitary).
  - **Status: PROVED** — `lean/CalChecks/Category/Monoidal.lean`: `cat_conc_left_unitary`, `cat_conc_right_unitary`, `cat_boost_moves_conc`.
    Note: Exact re-exports: a unitary on either factor fixes C, for every J. For every η ≠ 0, the boost diag(e^{η/2}, e^{-η/2}) has det 1 and sends C(1) = 1 to sech η ≠ 1. A specific witness is the honest form, since boosts cannot move C on product carriers, where C = 0.

## M5 Generator slice, wedge, three-way

- C5.1 `w U V := ¼(U adj V - V adj U)` is alternating, traceless, and equivariant:
  `w (G U Gᴴ) (G V Gᴴ) = G (w U V) G⁻¹` for `G ∈ S`.
  - **Status: PROVED** — `lean/CalChecks/Category/Wedge.lean`: `cat_wedge_self`, `cat_wedge_anticomm`, `cat_wedge_traceless`, `cat_wedge_equivariant`, `wedge_equivariant_aux`, `cat_wedge_equivariant_inf`.
    Note: Checked and honest. The wedge uses adjugate, which is the paper's bar for 2x2 matrices. Alternating and traceless hold for all U V in M2. Equivariance holds for every G in SL2 and all U V, and wedge_equivariant_aux covers any matrix with det = 1.
- C5.2 The induced linear map `Λ²_ℝ Herm → sl(2,ℂ)_ℝ` (traceless M2 over ℝ, dim 6) is bijective.
  - **Status: PROVED** — `lean/CalChecks/Category/Wedge.lean`: `wedgeLin`, `wedgeLin_apply`, `cat_wedge_bijective`, `wedgeEquiv`, `cat_finrank_wedge_source`, `cat_finrank_sl2R`.
    Note: Checked. The source is Mathlib's genuine exterior power over R of the real subspace of Hermitian matrices. The map comes from alternatingMapLinearEquiv, and wedgeLin_apply confirms it sends U∧V to w U V. Surjectivity is shown by explicit preimages; injectivity follows from equal dimensions (6 = 6).
- C5.3 `-det (Gram U V) = ¼ κ(w U V, w U V)` (EXISTING or PROVE; check W1–W4).
  - **Status: CORRECTED** (W4 on null planes; round 2, G2.1) — the identity and W1–W3 are proved in `lean/CalChecks/Category/Wedge.lean`; the printed W4 'a real root gives a boost-like plane' fails on null planes: `lean/CalChecks/Category/PlanesReps.lean`: `cat_w4_null_plane_counterexample`, `cat_w4_printed_false`, corrected trichotomy `cat_plane_timelike_iff`, `cat_plane_timelike_iff'`, `cat_plane_null_iff`, `cat_plane_spacelike_iff`, `cat_plane_radical_iff`, `cat_root_real_iff`. Wedge.lean names: `cat_gram_killing`, `cat_wedge_det_gram`, `cat_gram_trace`, `killingForm_real_traceless`, `cat_wedge_equivariant_inf`, `cat_wedge_timelike_boost`, `cat_wedge_spacelike_rotation`, `cat_wedge_root_real`, `cat_wedge_boostlike_of_pos`, `rev_cs_timelike`.
    Note: -det h = (1/4) kappa(w,w) holds for all Hermitian U V, with kappa Mathlib's real Killing form, which equals the paper's 8 Re tr on sl2. W1-W3 were already proved. W4 was only checked on two example planes; I added the general version for all Hermitian U V: a timelike vector in the plane implies -det h >= 0, and -det h > 0 implies the plane contains a timelike vector.
- C5.4 SU(2)-invariant real quadratic forms on Herm (under conjugation) form a 2-dimensional
  space spanned by `t²` and `|x|²`.
  - **Status: PROVED** — `lean/CalChecks/Category/Wedge.lean`: `cat_su2_invariant_quadratic`, `Qt_mem`, `Qx_mem`, `cat_su2_invariantForms_eq_span`, `cat_su2_invariantForms_linIndep`, `cat_su2_invariantForms_finrank`.
    Note: Checked. The statement quantifies over all real quadratic forms on Herm and all U in Matrix.specialUnitaryGroup. The invariant forms equal span{t^2, |x|^2}, the two are linearly independent, and the finrank is 2.
- C5.5 Slice form for any observer `u ∈ H³`: `det X = ⟨X,u⟩² - |X_⊥u|²` with
  `X_⊥u = X - ⟨X,u⟩ u` and `|X_⊥u|² := -⟨X_⊥u, X_⊥u⟩ ≥ 0`.
  - **Status: PROVED** — `lean/CalChecks/Category/Wedge.lean`: `cat_slice_form`, `cat_slice_perp_nonneg`, `cat_slice_perp_orth`, `cat_slice_rest`, `rev_cauchy_schwarz`.
    Note: Checked. It holds for every u in H3 and every Hermitian X. perp and perpSq are defined exactly as in the claim, not rigged. Nonnegativity is a genuine reverse Cauchy-Schwarz argument.
- C5.6 det∘(i·) = −det (EXISTING: det_I_smul); κ kills the centre (EXISTING);
  `Hom_{SU2}(Sym² 3, 1)` one-dimensional (EXISTING: invariant_form_unique);
  real Killing form signature (3,3) and Ad-invariant (EXISTING: killingForm_real*).
  - **Status: EXISTING** — `lean/CalChecks/Category/Wedge.lean`: `cat_det_I_smul`, `cat_killing_centre`, `cat_killingForm_centre`, `cat_invariant_form_unique`, `cat_invariant_form_one`, `cat_invariant_forms_one_dim`, `cat_killingForm_real_rotation`, `cat_killingForm_real_boost`, `cat_killingForm_real_orthogonal`, `cat_killingForm_real_signature`, `traceless_split`, `cat_killingForm_real_signature_all`, `cat_killingForm_real_ad_invariant`, `cat_det_su2_killing`.
    Note: The re-exports are definitionally the existing statements: det_I_smul, killing_centre, invariant_form_unique, killingForm_real_*, and det_su2_killing. The originals only gave the uniqueness half of one-dimensionality, and the signature only on pre-split matrices. I added the existence half (cat_invariant_forms_one_dim is now an iff) and the signature for every traceless A (via traceless_split, now a re-export of sl2_decomposition). Ad-invariance holds for every invertible G.

## M6 Gauge, holonomy as a functor

- C6.1 For a quiver with phases `A : edges → ℝ`, holonomy is a functor
  `Paths Q ⥤ SingleObj (Circle)` (or into `SingleObj` of unit complex numbers).
  - **Status: PROVED** — `lean/CalChecks/Category/Holonomy.lean`: `hol`, `hol_map`, `hol_edge`, `cat_hol_unique`, `cat_hol_functor`, `pathSum_comp`.
    Note: Checked. hol A = Paths.lift (e ↦ Circle.exp (A e)) is a real functor Paths V ⥤ SingleObj Circle for every quiver V and every phase assignment A. hol_map gives its value on a path as exp(i Σ A). It is the unique functor extending e ↦ exp(iA e).
- C6.2 A gauge change `θ : vertices → ℝ`, `A' e = A e + θ (tgt e) - θ (src e)`, gives a
  natural isomorphism `hol_A ≅ hol_A'` with components `exp(iθ)`.
  - **Status: PROVED** — `lean/CalChecks/Category/Holonomy.lean`: `gauge`, `gaugeIso`, `cat_gaugeIso_app`, `pathSum_gauge`, `cat_hol_iso_iff`.
    Note: Checked. gaugeIso : hol A ≅ hol (gauge A θ) for every θ, with components exp(iθ x) (proved by rfl). The converse cat_hol_iso_iff is a genuine iff over all A, A': the functors are isomorphic exactly when A' is a gauge change of A modulo 2π.
- C6.3 On loops `hol_A = hol_A'` (abelian: conjugation acts trivially; class function).
  - **Status: PROVED** — `lean/CalChecks/Category/Holonomy.lean`: `cat_loop_invariant`, `cat_hol_loop_gauge`, `cat_pathSum_loop_gauge`, `cat_U1_conj_trivial`.
    Note: Checked. The general lemma holds for any category C, any commutative group M and any natural isomorphism into SingleObj M: the two functors agree on every endomorphism. It is specialised to the gauge isomorphism on every loop, and the real loop phase is exactly gauge invariant.
- C6.4 Flux tube: holonomy factors through winding number via the character
  `m ↦ exp(i m Φ)`, a group hom `ℤ → U(1)` (EXISTING flux_* for the integral; prove the
  character is a hom and the factorization).
  - **Status: PROVED** — `lean/CalChecks/Category/Holonomy.lean`: `chi`, `chi_apply`, `cat_chi_hom`, `chiFunctor`, `cat_chi_periodic`, `winding`, `winding_spec`, `cat_flux_hol_factors`, `cat_winding_circle`, `cat_flux_hol_circle`, `cat_flux_invisible_iff`, `cat_flux_winding`.
    Note: χ_Φ is a MonoidHom Multiplicative ℤ →* Circle, with a functor Bℤ ⥤ BU(1). For every closed C¹ loop off the axis, the flux-tube holonomy exp(i(Φ/2π) Im∮dz/z) equals χ_Φ(w γ). The winding number is round(Im∮/2π); winding_spec shows it is the exact integer, so the rounding does no work. Added: w of the m-turn circle is m (w is onto ℤ), and the holonomy there is χ_Φ(m). Re-exports (flux_invisible_iff, flux_winding) match the originals in CalChecks.AharonovBohm. Homotopy invariance of w is not formalised; the paper itself cites it.
- C6.5 Dilations: `c (λ J) = |λ|² c J`, `tr` degree 1, `det` degree 2, `C` degree 0
  (EXISTING: conc_flux_blind, born_flux, lorentz_flux).
  - **Status: CORRECTED** (Φ = π; round 2, G2.6) — the printed 'C is flux-blind' fails at Φ = π (closure 0, so C = 0 for every J): `cat_conc_flux_pi_counterexample` (Holonomy.lean), `cat_flux_pi_closure_zero`; the corrected form holds for e^{iΦ} ≠ −1: `cat_conc_flux_phase`, `cat_conc_flux_phase_mod` (`lean/CalChecks/Category/PlanesReps.lean`). Holonomy.lean names: `cat_closure_dilation`, `cat_trace_degree`, `cat_det_degree`, `concRatio`, `cat_conc_degree`, `cat_conc_closure_dilation`, `cat_conc_flux_invariant`, `cat_conc_flux_pi_counterexample`, `cat_closure_equal_carriers`, `cat_born_flux`, `cat_lorentz_flux`, `cat_conc_flux_blind`, `cat_flux_pi_cancel`.
    Note: The scaling c(λJ) = |λ|² c(J) is proved for all J, not only invertible ones. tr has degree 1 and det degree 2. C = 4det/tr² has degree 0 for every X and every t ≠ 0, including tr X = 0. The re-exports of closure_equal_carriers, born_flux, lorentz_flux and conc_flux_blind are the same statements as the originals. Added: C∘c is unchanged by the flux whenever 1 + w ≠ 0, with a counterexample at w = -1 showing the hypothesis is needed.

## M7 Bell and compact structure

- C7.1 Port from `LiorUnitTesting/lean/bell-lorentz-invariant` (Lean 4.14) to 4.35:
  `eps_sl2_invariant`, `eps_unique_invariant`, `bell_joint_closure`, `correlation_neg_dot`.
  Deduplicate against existing `bell_correlation`.
  - **Status: PROVED** — `lean/CalChecks/Category/Bell.lean`: `eps_transform`, `eps_sl2_invariant`, `eps_unique_invariant`, `invariant_iff_span`, `bell_joint_closure`, `jointClosure_eq_singlet`, `mapState`, `correlation_neg_dot`, `correlation_neg_dot_pkg`.
    Note: Checked against the package sources: the statements match, up to the renaming eps→epsS, the different vec convention (harmless because |ε⟩⟨ε| is invariant under it), and qi,qj,qk = -e3,-e2,-e1. correlation_neg_dot is derived from the existing bell_correlation, so it is not proved twice.
- C7.2 `ε` makes ℂ² self-dual in Rep(S): `ε G ε⁻¹ = (Gᵀ)⁻¹` for `G ∈ S`.
  - **Status: PROVED** — `lean/CalChecks/Category/Bell.lean`: `eps_selfdual`, `eps_conj_GL`, `eps_intertwines`, `cap_unique`, `form_pullback`, `form_ext`, `compact_snake`.
    Note: eps_selfdual quantifies over all G : SL2 and states exactly εGε⁻¹ = (Gᵀ)⁻¹. cap_unique is Hom_Rep(S)(C²⊗C², C) = Cε, stated for all bilinear forms. Reviewer added compact_snake (snake identity and invariance of the cup).
- C7.3 Local bound for mixtures: for any finite set of hidden variables with probability
  weights and ±1 answer sheets, `|S| ≤ 2` (extends EXISTING chsh_local).
  - **Status: PROVED** — `lean/CalChecks/Category/Bell.lean`: `chsh_local_mixture`, `chsh_local_mixture_stochastic`, `chsh_local_attained`, `bell_no_local_model`.
    Note: Covers any Fintype Λ with nonnegative weights summing to 1 and ±1 answer sheets; the proof reuses the existing chsh_local. Reviewer added that the bound 2 is attained, and Bell's theorem in finite form: no such mixture reproduces the singlet correlations at the Tsirelson settings.
- C7.4 Tsirelson attained (EXISTING: chsh_tsirelson); marginals are ½·1 (EXISTING: bell_marginal_*).
  - **Status: PROVED** — `lean/CalChecks/Category/Bell.lean`: `cat_chsh_tsirelson`, `cat_bell_marginal_left`, `cat_bell_marginal_right`, `chsh_quantum_le`, `chsh_tsirelson_attained`, `jointClosure_marginals`, `jointClosure_local_expect`, `jointClosure_pure`.
    Note: The three re-exports are identical to the existing chsh_tsirelson and bell_marginal_*. New results: the bound holds for every unit setting of the actual quantum correlation; 2√2 is attained exactly; both partial traces equal ½·1; ϱ is a pure state (reviewer addition).

## M8 Necessity chain, causal order, kernel

- C8.1 `I^α` on characters `e^{sτ}` multiplies by `s^{-α}` (EXISTING: frac_integral_exp);
  `α ↦ s^{-α}` is a monoid hom `(ℝ≥0,+) → (ℂ,·)` with `I^0 = id`: a functor `B(ℝ≥0,+) ⥤ B End`.
  - **Status: PROVED** — `lean/CalChecks/Category/Necessity.lean`: `cat_frac_integral_exp`, `cat_fracInt_char`, `cat_fracInt_line`, `cat_fracInt_semigroup_char`, `charHom`, `charHomC`, `cat_charHomC_apply`, `fracFunctor`, `cat_fracFunctor_map_char`, `cat_fracFunctor_zero`, `cat_fracFunctor_add`, `liouv`, `charLine`, `cat_liouv_charLine`, `liouvLine`, `cat_liouvLine_apply`, `liouvHom`, `liouvFunctor`, `cat_liouvFunctor_map`.
    Note: The eigen-identity re-exports the EXISTING frac_integral_exp. The monoid hom α ↦ s^{-α} into (ℝ,·) and (ℂ,·) is proved. Reviewer addition: a functor B(ℝ≥0,+) ⥤ B End(ℝ·e^{sτ}) whose arrows are the actual Liouville operators I^α. I^0 = id is a convention, because Mathlib sets Γ(0) = 0. Functoriality is proved from the integral identity, not built into the definition. Covers real s > 0, where the integral converges.
- C8.2 Causal order on ℝ⁴ via Herm: `x ≤ y ↔ y - x` future causal (`det ≥ 0`, `tr ≥ 0`)
  is a partial order (reflexive, antisymmetric, transitive: the future cone is a convex cone);
  preserved by `S`-congruence and translations. `J⁻(x)` is `Over x`.
  - **Status: PROVED** — `lean/CalChecks/Category/Necessity.lean`: `FutureCausal`, `cat_futureCausal_iff_posSemidef`, `cat_futureCausal_herm`, `cat_futureCone_add`, `cat_futureCone_smul`, `cat_futureCone_salient`, `cat_futureCausal_congr`, `Event`, `instPartialOrderEvent`, `cat_causal_le_iff`, `cat_causal_le_coords`, `cat_causal_le_refl`, `cat_causal_le_trans`, `cat_causal_le_antisymm`, `cat_causal_translate`, `cat_causal_lorentz_iff`, `cat_causal_dilation_iff`, `causalPastEquivOver`, `cat_over_thin`, `cat_causal_not_total`.
    Note: Verified honest. There is a genuine PartialOrder on ℝ⁴ defined by the future cone (Hermitian, det ≥ 0, tr ≥ 0), shown equal to the PSD cone, convex and salient. It is preserved and reflected by every G ∈ SL(2,ℂ), by translations and by positive dilations. J⁻(x) ≃ Over x.
- C8.3 Spinor kernel `{±1}` (EXISTING: spinor_kernel). Surjectivity `S → SO⁺(1,3)`: CITED.
  - **Status: PROVED** — `lean/CalChecks/Category/Necessity.lean`: `cat_spinor_kernel`, `cat_spinor_kernel_converse`, `cat_spinor_kernel_ker`, `cat_lorentz_surjective`, `cat_lorentz_kernel_physlib`, `cat_physlib_map_is_congruence`, `cat_ker_eq_restricted_ker`, `spinorQuotientEquiv`, `cat_spinorQuotientEquiv_mk`.
    Note: The kernel {±1} re-exports the EXISTING spinor_kernel; the statement is identical. Surjectivity was printed as cited, but it is proved here using Physlib's toRestrictedLorentzGroup_surjective. Physlib's map is now shown to be the same Hermitian congruence G X G†. The factorisation S ⧸ ker(BS→BAut Herm) ≃* SO⁺(1,3) is built as a MulEquiv. Status upgraded from EXISTING plus CITED to PROVED.
- C8.4 Zeeman's theorem: CITED. Weighted colimit reading of the integral: reading only.
  - **Status: CITED** — `lean/CalChecks/Category/Necessity.lean`: `translateIso`, `lorentzIso`, `dilationIso`, `timeRev`, `cat_time_reversal_not_monotone`.
    Note: Zeeman's theorem Aut(M,≤) = Poincaré ⋊ dilations stays CITED. The hard direction, that every causal automorphism is affine, is deep and out of reach. The easy inclusion is proved: translations, all SL(2,ℂ) Lorentz maps and positive dilations are order isomorphisms Event ≃o Event, and time reversal is not monotone. The weighted-colimit reading is labelled 'a reading' in the paper and has no mathematical content to check.

## Round 2 (completeness critic)

Gaps raised by the completeness critic after round 1. New files: `Common.lean` (shared
Minkowski-form and Hermitian-subspace definitions, one copy after deduplication),
`Observers.lean` (G1), `PlanesReps.lean` (G2), `HolonomyPaths.lean` (G3), all in
`lean/CalChecks/Category/` and imported by `lean/CalChecks.lean`.

### G1 Observers (`Observers.lean`)

- G1.1 Observer frame, rapidity, purity. **PROVED**: `cat_obs_frame_exists`, `cat_obs_purity`, `cat_obs_vel_indep`.
  For every u ∈ H³ and frame G ∈ SL2 with G Gᴴ = u: cosh d([X],u) = mink(klein X, u) = 1/√(1−v²), v = tanh d, 1 − tr ϱ̂² = ½ sech² d; v is frame independent.
- G1.2 Born stabilizer. **PROVED**: `cat_born_stab_iff`, `cat_concU_stab`, `cat_born_stab_one_iff`.
  born u (G X Gᴴ) = born u X for all Hermitian X iff G u Gᴴ = u; stabilizer preserves C_u; at u = 1 it is SU(2).
- G1.3 Transitivity and strata. **PROVED**: `cat_SL2_transitive_C2`, `cat_null_ray_transitive`, `cat_cone_congr_iff`, `cat_boundary_congr`, `cat_observers_disagree`, `cat_observers_agree_stratum`.
  SL2 is transitive on ℂ² ∖ 0 (exactly, G v = w); both strata are S-invariant (iff); observers disagree on d but agree on the stratum.
- G1.4 Möbius action on rays. **PROVED**: `cat_mobius_finite`, `cat_mobius_infinity`.
- G1.5 Concurrence extremes. **PROVED**: `cat_conc_one_iff`, `cat_conc_zero_iff_det`, `cat_det_zero_iff_vecMulVec`, `cat_det_zero_iff_rank`, `cat_conc_zero_iff_product`, `cat_rank_one_left_ideal`, `cat_rank_one_left_ideal_unique`.
  C = 1 iff J = c·U (U unitary); C = 0 iff det = 0 iff rank ≤ 1 iff J = a bᵀ iff product state; rank-one left ideal with unique Hermitian trace-one projector.
- G1.6 Polar decomposition as a homeomorphism. **PROVED**: `cat_closure_posDef`, `cat_closure_onto_posDef`, `cat_closure_fiber`, `polarHomeomorph`, `cat_polar_fst`, `cat_polar_decomp`, `cat_polar_equivariant`, `psqrt_posDef`, `psqrt_eq_cfc_sqrt`, `pisqrt_eq_inv_cfc_sqrt`.
  GL2 ≃ₜ {P // PosDef} × U(2), U(2)-equivariant; `psqrt` agrees with Mathlib's `CFC.sqrt`. `cat_closure_fiber` is derived from `cat_closure_fibre`.
- G1.7 Velocity scaling and limits. **PROVED**: `cat_vsq_scale`, `cat_vsq_single_channel_bound`, `cat_vsq_single_channel_tendsto`, `cat_vsq_not_monotone`, `cat_vsq_real_branch_tendsto`.
  Scale invariance; v² ≤ K ε² for one channel and v² → 0; counterexample to monotonicity (Z = (0, i, 0, 0), r = ½: v² from 0 to ¾); v² → 0 when the real branch dominates (bound A/r⁴ + B/r²).

### G2 Planes and representations (`PlanesReps.lean`)

- G2.1 W4 on planes. **CORRECTED**: `cat_w4_null_plane_counterexample`, `cat_w4_printed_false`, `cat_plane_timelike_iff`, `cat_plane_timelike_iff'`, `cat_plane_pos_indep`, `cat_plane_spacelike_iff`, `cat_plane_null_iff`, `cat_plane_radical_iff`, `cat_root_real_iff`, `null_orth_timelike`.
  The printed 'real root → boost-like' fails on the null plane U = 1 + σz, V = σx (−det h = 0). Corrected trichotomy timelike / null / spacelike with the radical criterion; for Hermitian U, V: −det h > 0 iff U, V independent and the plane contains a timelike vector.
- G2.2 Left module vs Herm. **PROVED**: `cat_hom_left_herm_zero`, `cat_left_not_iso_herm`, `cat_neg_one_actions`, `cat_herm_irreducible`.
  Hom vanishes (target all of M2 under conjugation), no intertwining ℝ-linear equivalence, Herm is irreducible under SL2.
- G2.3 Invariant forms on su(2). **PROVED**: `cat_su2_adjoint_forms_eq`, `cat_su2_adjoint_forms_eq_span`, `cat_su2_adjoint_forms_finrank`, `cat_su2_adjoint_forms_symm`, `trB_mem`.
  All SU(2)-invariant bilinear forms on su(2) are ℝ·Re tr(AB) (finrank 1); symmetry is derived.
- G2.4 Sharp CHSH / Tsirelson. **PROVED**: `cat_chsh_le_sharp`, `cat_chsh_sharp_attained`, `cat_chsh_isGreatest`, `cat_chsh_sup`, `cat_tsirelson_sharp_le`, `cat_tsirelson_sharp_eq_iff`.
  Sharp bound over unit a, a' (IsGreatest and sSup); ≤ 2√2 with equality iff ⟪b, b'⟫ = 0.
- G2.5 Killing form on su(2). **PROVED**: `cat_su2_det_eq`, `cat_su2_neg_half_trace_sq`, `cat_killing_traceless_part`, `cat_killingForm_real_traceless_part`, `cat_su2_killing`.
  det A = |y|² = −½ tr A²; κ_ℂ(A,B) = 4 tr(A′B′) for all A, B; real form 8 Re tr(A′B′).
- G2.6 Concurrence under flux phase. **PROVED** (corrects C6.5): `cat_conc_flux_phase`, `cat_conc_flux_phase_mod`, `cat_flux_pi_closure_zero`, `exp_eq_neg_one_imp`.
  C invariant for e^{iΦ} ≠ −1 (equivalently Φ ≠ π + 2πk); at Φ = π the closure is 0; necessity via `cat_conc_flux_pi_counterexample` (Holonomy.lean).
- G2.7 Schur's lemma. **CITED** (Mathlib re-exports): `cat_schur_bijective_or_zero`, `cat_schur_bijective_of_ne_zero`, `cat_schur_end_divisionRing`, `cat_schur_end_isUnit`.
  Weyl semisimplicity of Rep_ℝ(SL2) is cited in a comment only; nothing depends on it.

### G3 Holonomy on paths (`HolonomyPaths.lean`)

- G3.1 Flat iff factors through a thin category. **CORRECTED**: `totalRel`, `totalRel_thin`, `cat_factors_thin_iff`, `cat_gpd_thin_iff_loops`, `cat_hol_thin_imp_loops`, `cat_hol_loops_not_imp_thin`, `holGpd`, `pathsToGpd`, `cat_hol_factors_freeGroupoid`, `cat_holGpd_edge`, `cat_holGpd_inv_edge`, `cat_holGpd_unique`, `cat_holGpd_thin_iff_loops`, `cat_hol_thin_of_gpd_flat`.
  On directed `Paths V` only the forward direction holds; counterexample s ⇉ t with phases 0, 1 (only empty loops, not thin). The corrected iff holds on `Quiver.FreeGroupoid`: holGpd factors through a thin category iff every groupoid loop has holonomy 1.
- G3.2 Continuous-path holonomy. **PROVED**: `lineInt`, `holC`, `lineInt_integrand_continuous`, `cat_lineInt_add`, `concat`, `cat_lineInt_concat`, `cat_holC_concat`, `cat_holC_add`, `cat_lineInt_reparam`, `cat_lineInt_reparam_reverse`, `cat_holC_reparam`, `gaugeForm`, `cat_lineInt_gauge`, `cat_holC_loop_gauge`, `cat_holC_gauge`, `lineInt_deriv_interior`, `lineInt_integrable_on`, `cat_lineInt_add_on`, `cat_lineInt_concat_on`, `cat_holC_concat_on`, `cat_lineInt_gauge_on`, `cat_lineInt_reparam_on`, `cat_holC_reparam_on`.
  The `_on` versions need only C¹ on [a, b] (one-sided derivatives at the ends): additivity, concatenation, multiplicative holonomy, gauge identity via FTC, reparametrisation by increasing C¹ diffeomorphisms. Over any real normed space. Packaging into a path category was not done.

Round 2 tally: 16 gap items, 13 PROVED, 2 CORRECTED (G2.1, G3.1), 1 CITED (G2.7).

## Matrix rows restated in this edition (EXISTING)

Rows of the Matrix edition that the Category edition restates. Each is already proved in the
core library (no second proof); names checked by grep against `lean/CalChecks/*.lean`.

| Row | Existing theorems (file) |
|---|---|
| Carrier | `e1_e2`, `trace_carrier_mul_conjTranspose`, `det_carrier` (Basic); `conj_splits_one_three` (Final); `carrier_coordsOf` (Complete) |
| Born | `cal_alpha_two`, `left_action_columns`, `half_turn`, `sign_character` (Complete); `hs_invariant` (Basic); `so4Equiv` (SO4); `sumSq_left` (RepTheory) |
| Lorentz | `H_idem`, `H_intertwines`, `A_intertwines`, `A_antiHermitian`, `det_congruence`, `det_herm` (Basic); `exists_gen`, `A_eq_I_smul_H` (Complete); `spinor_kernel` (Structure); `paravector_norm` (Extras); `dict_reverse`, `dict_involute`, `dict_cconj`, `dict_N`, `dict_scalar`, `dict_par`, `dict_apar`, `dict_Ips` (CliffordNative) |
| Purity | `purity_unit_trace`, `purity_velocity` (Basic); `purity_channels`, `vsq_lagrange`, `vsq_rotation`, `vsq_real`, `boltzmann_limit`, `vsq_eq_one_iff` (Complete) |
| Entanglement | `conc_sq`, `conc_eq_sqrt`, `conc_sech`, `schmidt_weights`, `lorentz_invariant_density` (SchrodingerEdge); `conc_density`, `conc_schmidt`, `purity_conc`, `conc_clifford` (Entanglement) |
| Generator | `det_gen` (Basic); `killingForm_gl2` (Structure); `threeway_su2` (ThreeWay); `threeway_spin3` (CliffordNative) |
| Gauge | `covariant_gauge`, `transport_solves`, `closure_transport`, `phase_central`, `center_ad_zero`, `closure_two_paths`, `born_two_paths`, `relative_phase`, `flux_closed`, `flux_pullback`, `flux_tube_holonomy`, `flux_winding`, `flux_tube_general`, `flux_triple`, `flux_periodic`, `flux_invisible_iff` (AharonovBohm) |
| Legend | `uniq_alpha`, `uniq_projector` (Basic) |
| Necessity | `weights_vector_sq`, `char_vector_sym` (RepTheory) |

## Summary (integration check)

- 53 claims: 43 PROVED, 4 EXISTING (C1.7, C2.13, C4.1, C5.6; re-exported, with additions),
  5 CORRECTED (C2.7, C3.3, C3.4, C5.3 W4 on null planes, C6.5 at Φ = π), 1 CITED (C8.4, Zeeman's
  theorem; the easy inclusion is proved). (The round-1 summary said 47 claims; the inventory
  lists 53 claim rows C1.1–C8.4, recounted here.)
- Round 2: 16 gap items, 13 PROVED, 2 CORRECTED, 1 CITED (see above). Nine Matrix-edition rows
  restated here are EXISTING (table above).
- The 12 files `Common`, `Bell`, `Closure`, `Galois`, `Holonomy`, `HolonomyPaths`, `Hyperbolic`,
  `Monoidal`, `Necessity`, `Observers`, `PlanesReps`, `Wedge` in `lean/CalChecks/Category/` are
  imported by `lean/CalChecks.lean`; `lake build CalChecks` succeeds (9144 jobs). One name clash
  was resolved in round 1: `vel` in `Hyperbolic.lean` was renamed `velCoord` (Galois.lean keeps `vel`).
  Round-2 deduplication moved the shared Minkowski-form items into `Common.lean` (one copy).
- Axiom audit: the `#print axioms` lines show only `propext`, `Classical.choice`, `Quot.sound`.
  No `sorry`, `admit`, `native_decide` or `axiom` anywhere in the library source.
- Category/ (14 files, all imported by `CalChecks.lean`) has 589 `theorem`/`lemma` declarations in
  source, including `Transpose.lean` (8) and `CausalPaths.lean` (4). The whole built library has 1029
  (440 in the 18 core files). `lake build CalChecks`: 9146 jobs, success. A whole-library audit with
  `Lean.collectAxioms` over all 1156 compiled theorem constants finds none beyond propext,
  Classical.choice, Quot.sound.
