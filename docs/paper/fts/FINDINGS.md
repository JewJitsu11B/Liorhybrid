# Findings: Field Theoretic Self-Attention, Matrix edition 5 (M) and Category edition 3 (C)

Rigor findings only. The per-tool evidence is in lean/AUDIT.md and falsify/*/FINDINGS.md, checks/FINDINGS.md.
Page numbers are given as M p. / C p.

## False as printed
1. **Isometry group.** M p.9 / C p.9 say "Isometry group SO⁺(1,3)". The isometry group of (Herm(2), det) is O(1,3): X ↦ −X,
   X ↦ adj X and X ↦ Xᵀ preserve det and lie outside SO⁺(1,3). The cited theorems only show that congruences are isometries.
   Sources: Lean audit, Sage.
2. **"Two isomorphisms, I ↦ ±i".** M p.1 and p.9, C p.1 and p.9. There are infinitely many real-algebra isomorphisms
   Cℓ(3,0) ≅ M₂(ℂ): Ad_U ∘ φ for every U, all preserving reversion, conjugation, norm and scalar part. They fall into two
   classes according to whether I ↦ i or I ↦ −i. Lean `cat_iso_Ips` proves only that the image of I is ±i. Sources:
   Lean, Sage (G = [[1,1],[0,1]]), Hypothesis (U = diag(1,i)).
3. **Killing-form scale.** M p.13 / C p.12 state −det h = ¼κ(A,A). That holds for the real Killing form κ_ℝ = 8 Re tr, which is
   what Lean uses. With κ = 4 tr(A′B′) as defined on M p.12 it is ½κ. Example: U = 1, V = σ_z gives −det h = 1, κ_ℂ = 2,
   κ_ℝ = 4. Sources: Lean, Sage, SymPy, CrossHair control.
4. **Theorem count.** M p.19 / C p.17–18 give 1029 theorems and lemmas; the library at HEAD has 1174. 1029 excludes the
   145 in StrongCP/, which CalChecks.lean imports. The 589 Category figure is correct. Sources: Lean, Sage counts_lean.
5. **Zeeman citation.** M p.18 / C p.17 say "Poincaré ⋊ dilations". Zeeman's theorem gives the orthochronous group:
   time reversal reverses the causal order, so it is excluded. Source: Sage.

## Correction not backed by Lean
6. **Effects.** The [corrected] effects statement (M p.9 / C p.8: functional ≥ 0 on Herm⁺ ⇔ E ⪰ 0) has no Lean
   theorem and no Lean counterexample to the old wording. The papers say every [corrected] item has both. Source: Lean audit.

## Under-specified or stronger than what is proved
7. **C = 0 at Φ = π.** M p.14 / C p.13 [corrected]. The closure is 0, so C = 2|det J|/tr JJ† is 0/0. "C = 0" holds
   only under Lean's x/0 = 0 convention. Also, "Φ ≠ π" should read e^{iΦ} ≠ −1, i.e. Φ ∉ π + 2πℤ; the sentence below the
   display already says this. Sources: Lean, Z3, SymPy, Arb.
8. **Continuous paths.** M p.14 / C p.13 claim line-integral results "for continuous paths". Every cited theorem
   assumes C¹ paths, and `lineInt` silently uses a derivative of 0 where the path is not differentiable. "F = dA unchanged" is
   not formalised. Source: Lean.
9. **Iᵅ.** M p.18. `fracFunctor` is s^{−α}·id on all functions, which is not Iᵅ. The semigroup law is proved only on
   e^{sτ} with real s > 0, while the paper states complex s with Re s > 0. Source: Lean.
10. **Open vs closed ball.** M p.1 / C p.1, Clifford column. "⟨q⟩₀ > |⟨q⟩₁|" gives the open ball, which leaves out the
   pure states; the other columns say the closed Klein model. It should be ≥ with q ≠ 0. Sources: Sage, SymPy.
11. **Closed Klein model.** Lean has the open cone ≅ H³ and the boundary rays ≅ ℂP¹ as separate bijections. Nothing
   covers the closed ball as a whole, or the equivariance of the projection onto it. Source: Lean.
12. **Purity and concurrence against an observer u.** M p.10, 11, 16 / C p.9, 11, 15. These identities hold for general u
   only with ϱ̂ taken in the observer's frame (as Lean `cat_obs_purity` states); read literally they fail for u ≠ 1.
   Kept counterexample: J = diag(2,1), G = diag(2,1/2). Source: Hypothesis.
13. **Effects summing to the observer.** M p.2, 9, 17 / C p.2, 8. As matrices this holds only at u = 1. A boosted detector
   sums to adj u = u⁻¹, with Σ tr(E_n X) = 2⟨X,u⟩. The papers' computations are all at u = 1. Source: SymPy.
14. **Doppler factors.** M p.11 / C p.11. The Schmidt weights are e^{±η}/(2 cosh η): proportional to the Doppler
   factors e^{±η}, not equal to them. The display on the same page is right. Source: SymPy.
15. **Units.** M p.7, 18 / C p.6–7, 17.
   - With k = δ(τ − τ₀), the memory term is a surface integral with units [J]·m⁴/s, so T^{α=2,δ} = 2J(x) + J(x′) needs
     δ⁴(x′ − x′₀).
   - Using α both as the weight and as the order of the fractional integral needs a time scale τ₀ that the paper does
     not state.
   Source: Pint.
16. **Smaller gaps between text and Lean.**
   - The coequalizer is proved in Type and TopCat, not in [BS, Top].
   - Invariance of v and C is proved only for complex conjugation (the non-invariance counterexamples are correct).
   - Of the Aharonov–Bohm worked cases, only the circle is in Lean.
   - The tag `closure_right_unitary` is ambiguous (it exists in both CalChecks.AB and CalChecks.StrongCP).
   - Citations: there is no reference list. Many named results are given without a reference, and the companion-paper
     pointers (Eq. 49, Thm 6.1, …) have no bibliographic data. ⊤∘U = ⊤ is an instance of the causality axiom, not
     the axiom itself.

## Confirmed
Every other computational claim checked holds: the M₂(ℂ)/Cℓ(3,0) dictionary, the signatures (1,3) and (3,3), the Killing
values, the three-way identity, Born/Bloch, Schmidt and concurrence, Möbius, Kronecker, Tsirelson 2√2 (attained iff
b·b′ = 0), CHSH mixtures ≤ 2, the uniqueness of α = 2 and λ = ±1, the naturality and functoriality squares, the slice
equivalence and Frobenius reciprocity on finite test cases, and the [corrected] counterexamples for Def 1, the W4 null
plane, and v and C. The Lean library builds (9149 jobs). All 305 cited constants depend only on
{propext, Classical.choice, Quot.sound}. There are no sorry, admit, native_decide or axiom declarations.
