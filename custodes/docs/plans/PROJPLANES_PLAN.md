# Projective planes, the Hurwitz tower and what still needs more memory

Status as of 2026-12-15, branch `claude/gracious-newton-zfvqlr`. Every Lean theorem below is checked
under `custodes/lean` (Lean 4 v4.35.0 + Mathlib tag `v4.35.0`, commit 56a0058), with `#print axioms` ⊆
{propext, Classical.choice, Quot.sound}, and is backed by an independent exact Python check.

## 1. Where each item stands

| Item | Kernel-checked (Lean) | Python only | Not certified |
|---|---|---|---|
| ℝP² | H² ≅ ℤ/2, H¹ = 0 (Smith certificates; Δ-complex and 6-vertex simplicial) | — | — |
| ℂP² (Kühnel–Banchoff, 9 vertices, 36 facets) | H⁰…H⁴ = ℤ,0,ℤ,0,ℤ (`cp2_H0`…`cp2_H4`); ring ℤ[x]/(x³), ⟨x⌣x,[ℂP²]⟩ = −1 (`cp2_ring`) | `check_projplanes.py` re-derives it | AW = cup product on cohomology; simplicial = singular; complex ≅ ℂP² (background) |
| ℍP² (Brehm–Kühnel, 15 vertices, 490 facets) | Sparse ring certificate: F fundamental cycle (`hp2_F_cycle`), x4 cocycle (`hp2_x4_cocycle`), ⟨x4,z4⟩ = 1 (`hp2_pair`), ⟨x4⌣x4,F⟩ = −1 (`hp2_cup`), `hp2_ring` | **Groups** H⁰…H⁸ = ℤ,0,0,0,ℤ,0,0,0,ℤ (unit-pivot elimination, torsion-free) in `check_projplanes.py`; `check_hp2_sparse.py` re-checks the Lean data | Groups in the kernel (**needs more memory, §2**); complex ≅ ℍP² (Gorodkov 2019, background) |
| 𝕆P² | Algebraic core of the attaching map: `Oct.hopf_sphere` ((Na−Nb)² + N(2āb) = (Na+Nb)²), `Oct.N_mul` | — | The ring: no explicit finite triangulation exists (≥ 27 vertices, Brehm–Kühnel 1987); Hopf invariant one is Adams (background). **Not a memory problem.** |
| Hurwitz tower | `quat_not_comm`, `Oct.not_associative`, `Oct.alt_left`, `Oct.N_mul`, `sed_zero_divisor`, `sed_norm_not_mul`, `sed_not_alternative` | `check_hurwitz.py` (6,206 checks) | Hurwitz's theorem, Adams' theorem (background) |
| Posters (magic square, G₂, Clifford, Herm(2,A)) | — | `check_posters.py` (238 checks) | The user's `ClosureMn.lean` and magic-square Lean files are not in any repository reachable from the cloud session; push them to Liorhybrid to bring them under the gates |

## 2. Hard memory limits hit on the 15 GB cloud machine (needs local hardware)

Measured with `ps` RSS of the `lean` process, one file at a time (never build heavy modules in parallel):

| Check | Result on 15 GB |
|---|---|
| ℂP² `CP2/Data.lean` | 4.5 GB |
| ℂP² `CP2/Deg2.lean`, `Deg3.lean` (dense split certificates, 90×84 and 36×90) | 4.6 GB, 140–165 s each |
| ℂP² as one file | OOM at 15 GB (hence the per-degree split) |
| ℍP² cup pairing ⟨x4⌣x4,F⟩ as one declaration | **killed at 12.6 GB after 57 s** |
| ℍP² cocycle check, 49 facets in one declaration | **killed at 12.4 GB**; ~0.25 GB per facet within a declaration |
| ℍP² chunked (7 facets per declaration, 7 per file, 10 files) | ≈ 5 GB per file, ≈ 2 min per file |
| ℍP² fundamental cycle (sort 4,410 face terms) | 5.5 GB, 26 s |
| ℍP² `K.Nodup` (490 facets) | 8.6 GB, 40 s |
| G3 independent replay of the whole library (62 modules, 12,789 roots, closure 40,932 declarations) incl. ℂP²/ℍP² | PASS: leanchecker and nanoda accept; 72 min, peak 6.5 GB (leanchecker) |
| ℍP² **groups**, dense split certificates R·δ = 1 + δL (+ r zᵀ) | **not attempted**: coboundaries up to 4515 × 4230; ℂP² at 90 × 84 already needs 4.6 GB, so dense ℍP² is far outside 15 GB and probably outside 96 GB with the current `List ℤ` encoding |

**Needs to be done on local hardware (the user's 96 GB machine):** the kernel certificate for the
ℍP² cohomology groups. Two routes, in order of preference:

1. **Sparse elimination certificate (preferred; may fit even in 15 GB).** The Python check already
   reduces every ℍP² boundary matrix completely with ±1 pivots. Record the pivot sequence as the
   certificate and prove in Lean, once, that a sequence of unit-pivot row/column operations is a
   change of basis over ℤ (so the Smith form is all ones and the homology is free with the stated
   ranks). Then check the sequence sparsely and in chunks, like `Matrix/Sparse.lean`. Deliverables:
   `Custodes/Matrix/UnitPivot.lean` (soundness), a generator `python/gen_hp2_groups.py`, chunk
   modules `Topology/HP2/Groups*.lean`, theorems `hp2_H0`…`hp2_H8` in the same form as `cp2_H*`
   (`Cohom … ≃ₗ[ℤ] ℤ` or `ker = range`), each with `_sat` witnesses, registry entries and an
   independent Python check.
2. **Dense split certificates on 96 GB.** Reuse `gen_projplanes.py` (it already writes the ℂP² form)
   with row-split checks; build one degree per file, one file at a time, and record peak RSS. Expect
   this to fail for degrees 4–6 even at 96 GB; use route 1 if it does.

After either route: H⁴ ≅ ℤ and H⁸ ≅ ℤ together with `hp2_pair`, `hp2_cup` give the ring ℤ[x]/(x³),
|x| = 4, in the kernel up to the background facts (AW = cup product; simplicial = singular;
complex ≅ ℍP²). Add an `hp2_ring_full` theorem that packages it, cite it in the explainer, and move
the ledger row "ℍP² groups, 𝕆P²" accordingly.

## 3. 𝕆P²: what would be needed

Not memory. A finite model is missing. 𝕆P² is smooth, so triangulations exist (Cairns–Whitehead),
but the general constructions are not explicit and enormous; a combinatorial 16-manifold that is not a
sphere needs at least 27 vertices (Brehm–Kühnel 1987), whether a 27-vertex 𝕆P² exists is open, and no
explicit triangulation is known to us. Options:
(a) build one (research problem; the sparse machinery of `Matrix/Sparse.lean` would then check the
ring the same way as ℍP², scaled up by orders of magnitude, certainly a 96 GB job); (b) formalize
the cochain-level argument via a CW structure and the Hopf invariant of the octonionic Hopf map
(large formalization, not a computation). Until then the explainer says the ring is background and
certifies only `Oct.hopf_sphere`.

## 4. Other open items on this line

- Cochain-level cup product in Lean (Alexander–Whitney with the Leibniz rule δ(x⌣y) = δx⌣y ± x⌣δy),
  so that "⟨x⌣x, F⟩ is an invariant of the class of x" is proved rather than background.
- Bring the user's poster Lean files (`ClosureMn.lean`, magic square) into `custodes/lean`, under G1/G2/G4.
- Explainer rev. 9 is a watermarked draft: run the §8 three-person audit and the §9 checklist of
  `docs/paper_standard/PAPER_STANDARD.md` (repository root) before release; pin the release commit.

## 5. The 27-vertex search (handed to a separate session)

Tool: `custodes/python/search_projplane.py` (pysat with CaDiCaL: `pip install python-sat`). It encodes
the necessary conditions for a Brehm–Kühnel "manifold like a projective plane" on n = 3m + 3 vertices
(d = 2m): neighbourliness (every (m+1)-set is a face), complementarity (exactly one of A, V∖A is a
face for m+2 ≤ |A| ≤ ⌊n/2⌋) and pseudomanifold (every d-set in 0 or 2 facets), with facets a union of
orbits of a chosen permutation group G.

Validated (`python3 search_projplane.py validate`, a few minutes on 15 GB): with Aut of the
Kühnel–Banchoff complex (order 54) it returns 2 solutions including ℂP²₉; with the A₅ generators of
`gen_projplanes.HP2_GENS` it returns 6 solutions including the Brehm–Kühnel ℍP²₁₅, all with 490
facets, pseudomanifolds, mod-2 Betti numbers (1,0,0,0,1,0,0,0,1). (Brehm–Kühnel report three
15-vertex examples; sorting the 6 into isomorphism classes is a first task.)

For n = 27 (𝕆P² attempt): `orbits()` enumerates all k-subsets in a Python dict, which for 27 vertices
means up to C(27,13) ≈ 2·10⁷ subsets per size; rewrite it with numpy bitmask arrays and run on the
96 GB machine. Candidate groups act on 27 points: W(E₆) (order 51,840, on the 27 lines of a cubic
surface) and its subgroups, AGL(3,3) and subgroups, and the cyclic/metacyclic groups of order dividing
27·26. Any candidate must then pass: pseudomanifold; every vertex link a combinatorial 15-sphere (at
least: homology of links); integral homology ℤ,0⁷,ℤ,0⁷,ℤ; then the sparse kernel certificate
(`Matrix/Sparse.lean`, as for ℍP²). Identifying a candidate with 𝕆P² is a further research step (as
Gorodkov 2019 was for ℍP²).
