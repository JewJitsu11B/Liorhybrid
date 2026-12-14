# Strong CP paper: Lean verification

Paper: "Strong CP as a Property of the Algebraic Medium: θ̄ = 0 from the Ordering of the Exceptional Chain".
Lean files: `lean/CalChecks/StrongCP/{Gluon, G2, Masses}.lean` (145 theorems), imported by `CalChecks.lean`.
`lake build CalChecks` succeeds (9149 jobs); a `Lean.collectAxioms` audit of all 1330 compiled theorems
finds only `propext`, `Classical.choice`, `Quot.sound`. No `sorry`, `admit` or `native_decide`.
Two proofs in `G2.lean` raise `maxHeartbeats` (time budget only; checking is not weakened).

The premises (1 to 4) are statements about the medium and are not formalized. Everything the paper
derives by computation is.

| Paper item | Script checks | Status | Lean |
|---|---|---|---|
| Lemma 1, matrix form F² = (E²−B²)𝟙 + 2i(E·B)𝟙 | B1–B3 | PROVED | `Fmat_sq`, `half_trace_Fmat_sq`, `lemma1_link` |
| Lemma 1, index form F_{μν}F^{μν} = −2(E²−B²) | B1–B3 | PROVED | `metric_contraction`, `fieldTensor_spec` |
| Lemma 1, ε^{μνρσ}F_{μν}F_{ρσ} = −8 E·B | B1–B3 | CORRECTED (convention) | `dual_contraction` (−8, ε^{0123} = +1), `dual_contraction_lower` (+8, ε_{0123} = +1), `eps_0123` |
| Lemma 2, totally antisymmetric rank-4 tensors are multiples of ε; every metric contraction vanishes | B4–B6 | PROVED | `alternating_four_forms_one_dim`, `totally_antisymmetric_eq_smul_levi`, `altFF_every_metric_contraction`, `altFF_dual_contraction` |
| θ drops out of the field equations (Euler–Lagrange term ε^{μνρσ}∂_μ∂_ρA_σ = 0 for C² A) | — | PROVED (added) | `eps_contract_symmetric`, `theta_EL_vanishes` |
| Abelian θ density is a total derivative, ∂_μK^μ with K the Chern–Simons current | — | PROVED (added) | `theta_total_derivative`, `csCurrent` |
| Lemma 3, c: Λ²(Im 𝕆) → Im 𝕆 has rank 7, kernel 14 | A1–A5 | PROVED | `c_surjective`, `finrank_range_c`, `finrank_ker_c`, `phi_antisymm`, `phi_triples` |
| Lemma 3, ker c closed under commutator; ker c = Der(𝕆) (derivations of the 7D cross product) | A1–A5 | PROVED | `g2_lie_mem`, `g2Lie`, `isDer_iff_mem_g2` |
| Lemma 3, stabilizer of an imaginary unit has dimension 8, complement 6; 14 = 8 ⊕ 3 ⊕ 3̄; stabilizer ≅ 𝔰𝔲(3) | A1–A5 | PROVED | `finrank_stab`, `isCompl_stab_mSub`, `finrank_g2_eq_stab_add_m`, `stab_comm_Jmat`, `evE1_equivariant`, `stab_iso_su3` |
| Theorem 2, det(M_uM_d) = m_u m_c m_t m_d m_s m_b > 0, arg = 0, in every common basis (any n) | C3, C4, C7, C9 | PROVED | see `Masses.lean` (Theorem 2 block) |
| Remark 5, a separate right rotation shifts arg det, leaves masses and closures unchanged | C8 | PROVED | see `Masses.lean` (Remark 5 block) |
| Lemma 4, det[M_u, M_d] = 2i J (mass differences), J = PDG J_CKM, for every unitary V | C6 | PROVED | `jarlskog_eq_pdg` and the Lemma 4 block |
| Premise 4 as a closure: det(JJ†) = \|det J\|², arg = 0; (JU)(JU)† = JJ†, det(JU) = det J det U | — | PROVED (added) | see `Masses.lean` (closure block) |
| Only θ̄ = θ + arg det M is basis-independent (chiral rotation bookkeeping, mod 2π) | — | PROVED (added) | `thetaBar` and its invariance / counterexample theorems |
| Corollary 1, θ̄ = 0 given θ_QCD = 0; det[M_u,M_d] ≠ 0 iff masses distinct and J ≠ 0 | — | PROVED (θ_QCD = 0 is the hypothesis Theorem 1 supplies) | see `Masses.lean` (Corollary block) |

Notes.
- Lemma 1's −8 holds with ε^{0123} = +1 (upper ε against lower F); with ε_{0123} = +1 it is +8. The paper does not state its convention.
- J_CKM ≠ 0 is an empirical input, not derived.
- Theorem 1 (θ_QCD = 0) rests on Premises 1 to 3 and is not a computation; Lean supplies its computational inputs (Lemmas 1, 2) and the facts that θ is invisible to the field equations and is a total derivative.
