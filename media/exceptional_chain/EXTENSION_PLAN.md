# Extending the strong CP video through E₈ × E₈ and the closing step

The current video (4:57) goes O → G₂ → F₄. Then it rotates F₄ onto its Coxeter plane and reads the three constants. The extension adds the rest of the chain:

E₆ → E₇ → E₈ → E₈ × E₈ → Cl(1,8) → Cl(1,9).

Each rung is restricted to the same inherited G₂ Cartan plane, so every rung lands on the hexagram the viewer already knows. Rings show stacked multiplicities, as they do at F₄ now.

## 1. Root counts on the G₂ plane

Verified by projecting the explicit E₈ roots onto a G₂ Cartan plane. The roots are written in D₈ coordinates: ±eᵢ±eⱼ and ½(±1,…) with an even number of minus signs. The plane is x₁+x₂+x₃ = 0 inside span(e₁,e₂,e₃). E₇ is the set of roots ⊥ e₇+e₈, and E₆ is the set of roots ⊥ {e₇+e₈, e₆−e₇}.

| Rung | Roots | Long ×(6 tips) | Short ×(6 inner) | Origin | Check | G₂ branching |
|---|---|---|---|---|---|---|
| G₂ | 12 | 1 | 1 | 0 | 6+6 | 14 |
| F₄ | 48 | 1 | 6 | 6 | 6+36+6 | (14,1)+(7,5)+(1,3) under G₂×SU(2) |
| E₆ | 72 | 1 | 9 | 12 | 6+54+12 | (14,1)+(7,8)+(1,8) under G₂×SU(3) |
| E₇ | 126 | 1 | 15 | 30 | 6+90+30 | (14,1)+(7,14)+(1,21) under G₂×Sp(6) |
| E₈ | 240 | 1 | 27 | 72 | 6+162+72 | (14,1)+(7,26)+(1,52) under G₂×F₄ |
| E₈×E₈ | 480 | 2 | 54 | 144 | 12+324+144 | diagonal G₂ in both factors |

How the columns follow from the branching:
- **Short multiplicity:** 1 plus the dimension of the partner of the 7. For E₈ that is 1 + 26 = 27.
- **Origin count:** the G₂ zero weights (2 from the 14, one per 7, plus the whole centraliser) minus the rank. For E₈ that is 2 + 26 + 52 − 8 = 72.
- **Squared lengths:** 2 for long and 2/3 for short, so the ratio is √3 at every rung. This holds for every rung, not just G₂.
- **E₈ × E₈:** assumes the diagonal restriction (the same G₂ in both factors). The video says so on screen.

## 2. Windings (paper, Table 1 and A.2)

| Step | Phase | Character | Cumulative on arrival | Becomes available (paper) |
|---|---|---|---|---|
| G₂ | — | — | 0 | colour SU(3) as stabiliser of e₇; θ_QCD read here |
| G₂ → F₄ | 1π | Hodge | 1π | first Hodge dual: orientation only |
| F₄ → E₆ | 2π | tensor | 3π | 27 is complex |
| E₆ → E₇ | 4π | spinor | 7π | decoherence begins; Higgs at E₇/E₆ (dim 55); α read at E₇; 56 pseudoreal |
| E₇ → E₈ | 4π | spinor | 11π | split 248 = 120 ⊕ 128; confinement emerges; 128 real, Weyl |
| E₈ → E₈×E₈ | 4π | spinor | 15π | one real 128 per factor |
| Cl(1,8) → Cl(1,9) | 1π | Hodge | 16π | closing Hodge dual; Cl(1,9) ≅ M₃₂(ℝ), 512 → 1024; Majorana–Weyl |

The `winding(t)` code already holds 1, 2, 4, 4. It needs the last 4π and 1π added. Everything in this table is narrated "by the premises". The root counts are narrated as properties of the algebra.

## 3. New sections, inserted after F₄ and before the readouts

Each rung uses the same layout: hexagram on the left with ring labels, text panel on the right, ledger and winding dial below.

1. **E₆ (≈30 s).**
   - 78 = 52 + 26.
   - The rings grow: inner ×9, centre ×12.
   - +2π tensor; the dial reaches 3π (one and a half turns).
   - Constraint: the 27 is complex, so it gives no real half-spinor.
2. **E₇ (≈40 s).**
   - 133 = 78 + 1 + 27 + 27; inner ×15, centre ×30.
   - +4π spinor → 7π.
   - Decoherence begins.
   - The Higgs coset E₇/E₆ has dimension 133 − 78 = 55, and 28 = ½·56. This ties to the m_H tag on the ledger.
   - α is read here, which lights the 133 tag.
   - The 56 is pseudoreal.
3. **E₈ (≈40 s).**
   - 248 = (133,1) + (1,3) + (56,2); inner ×27, centre ×72.
   - E₈ ⊃ Spin(16): 248 = 120 + 128. The 120 is geometric and the 128 spectral, which ties to the 128 tag on the ledger.
   - +4π → 11π.
   - Confinement emerges.
   - The 128 is real and Weyl.
4. **E₈ × E₈ (≈30 s).**
   - The tips double to ×2; inner ×54, centre ×144.
   - On-screen note: "diagonal restriction: the same G₂ in both factors".
   - +4π → 15π.
5. **Closing step (≈30 s).**
   - The hexagram fades and the Clifford ladder appears: Cl(1,8) ≅ M₁₆(ℝ)⊕2 → Cl(1,9) ≅ M₃₂(ℝ), with 512 → 1024.
   - Bott: Cl(p, q+8) ≅ Cl(p,q) ⊗ M₁₆(ℝ).
   - The volume element squares to +1, so the module splits into Weyl halves.
   - +1π Hodge, the second Hodge dual; the dial reaches 16π, eight full turns.
6. **Coxeter gallery (optional, ≈30 s).**
   - The F₄ spread rotation exists now; E₆ (h = 12), E₇ (h = 18) and E₈ (h = 30) would follow it.
   - This is the same rotation trick as at F₄, and it is purely visual.
7. **Readouts (existing coda).**
   - This becomes the final section, so the forward and backward paths run over a chain the viewer has now seen in full.

Estimated length: about 7:30 with the gallery, about 7:00 without.

## 4. Code changes (render_chain.py)

- **Root data:** E₆, E₇, E₈ roots from the D₈ construction above, projected to the G₂ plane. The tip/inner/centre counts are computed at import and asserted against the table, so the labels can never drift from the data.
- **Timeline:** new segments `e6`, `e7`, `e8`, `e8e8`, `close` and optional `cox` in `T`. `winding(t)` gains + 4·seg(e8e8) + 1·seg(close).
- **Ledger:** add nodes for E₈×E₈ and Cl(1,9) on the chain row. Light the 133, 128 and 28/55 tags at E₇ and E₈ when their rungs arrive.
- **Dial:** counts full turns past 2π (for example "winding 7π"), with turn ticks around the rim.
- **Narration:** new NARR entries in the "by the premises" framing, with equations explained in words. New lexicon entries for Bott and Majorana, plus CAPTION_SUBS for the new phrases (55, 28/55, 120 + 128, 512 → 1024).
- **Captions:** regenerate CAPTIONS.md and NARRATION_IPA.md.

## 5. Checks (same commit)

`media/exceptional_chain/checks/check_rungs.py`: exact SymPy, labelled, exiting non-zero on failure.
- R1: E₈ root count is 240, with all norms 2.
- R2–R5: projected multiplicities for E₆, E₇, E₈ and E₈×E₈ match the table, using exact rational projections.
- R6: the dimension identities of all four branchings.
- R7: projected squared lengths are 2 and 2/3 (ratio √3).
- R8: winding sum 1+2+4+4+4+1 = 16, with cumulative values 1, 3, 7, 11, 15, 16.
- R9: dim E₇/E₆ = 55 and 28 = ½·56.

Add the directory to `SYMPY_EXTRA` in scripts/check.py.

## 6. Decisions open

- Whether to include the Coxeter gallery.
- Whether E₈ or the closing step gets an on-screen line like the Stark (G₂) and Lenard (F₄) ones.
