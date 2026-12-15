# SageMath second implementation: findings (FTS paper, Matrix edition 5 and Category edition 3)

Folder: `docs/paper/fts/falsify/sage/`. Run every script with
`PATH=/opt/miniforge/envs/sage/bin:$PATH sage <script>.py` (or `python3 <script>.py` with the same PATH; Sage 10.10
with GAP via libgap). `counts_lean.py` needs only Python and git.

## Scripts and results

| Script | Covers | Result |
|---|---|---|
| `sage_lie.py` | Killing forms of gl(2), su(2), u(2), sl(2,C)_R, so(1,3) (Sage `killing_form_matrix` from structure constants); signatures; sl(2,C)_R = so(1,3) with Killing carried to Killing; det on Herm and on the generator slice; det A = -1/2 tr A^2 = -1/8 kappa on su(2); three-readout identity; wedge Lambda^2 Herm -> sl(2,C)_R (bijective, equivariant, -det h = 1/4 kappa_R); timelike / null / spacelike planes | PASS 56 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `sage_reps.py` | Hom_K(V, Herm) = 0, Hom_K(Sym^2 V, Herm) = R c; Hom_S(V, Herm) = 0; invariant functional on Herm = 0; End_S of Herm, V (left), V (congruence); invariant quadratics of SU(2) on 3, 1+3, u(2); eps unique invariant form; Sym^2 C^2 = (1,0); Weyl-character decompositions of (1/2,1/2)^2, Lambda^2, Sym^2; restriction to SU(2); Frobenius-Schur types (WeylCharacterRing and, independently, GAP on SL(2,5) = 2I) | PASS 50 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `sage_groups.py` | ker(SL(2,C) -> GL(Herm)) = {+-1} (Groebner); Stab(1) = SU(2) (ideal equality); Lie stabilisers and orbit dimensions (H3 = S/SU(2), CP^1 = null rays, right U(2) free on GL, U(1) on rank one); transitivity on H3 (exact Cholesky); Moebius action; (SU(2) x SU(2))/Z2 = SO(4) on 2O x 2O (1152 elements, kernel 2); det J = sum Z_a^2; isometries of det; Zeeman / causal order; Gal(QQ(i)/QQ); pi_1 and H_1 of R^3 minus an axis | PASS 53 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `sage_clifford.py` | Sage CliffordAlgebra Cl(3,0) vs M2(C): isomorphism, grades 1,3,3,1, I central with I^2 = -1, reversion -> dagger, Clifford conjugation -> adj, norm = det, traces vs scalar parts, grade blocks -> Herm / u(2) / su(2), channel-unit table, I -> +-i only, second isomorphism, invariance of readouts under automorphisms | PASS 48 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `sage_category.py` | Task 2: slice equivalence [BG,Set]/(G/H) = [BH,Set] on S3 > C2 (brute force), S4 > S3, S4 > D8; Res -| Ind on G-sets (counts); Frobenius reciprocity on SL(2,5) > SL(2,3) and S4 > D8 (GAP), Ind 1 = permutation character; FdHilb cup/cap snake equations; map-state duality; closure = partial trace = (id (x) T); causality T o U = T (symbolic SU(2)); Choi matrices (partial trace, discard, congruence CP; transpose not CP); purification uniqueness examples; dagger functoriality; strict monoidality, tr and det on (x); effects and the contragredient pairing; Bell singlet, E(a,b) = -a.b, answer sheets, 2 sqrt 2 attained | PASS 71 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `counts_lean.py` | The printed Lean counts (1029 / 589 / 14 Category modules), counted at git HEAD | PASS 12 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `sgcommon.py` | Shared helpers (typed Sage protocol, PASS/FAIL tally, exact QQ(i) helpers) | (module) |

Every script prints one final `PASS n / FAIL m` line and exits 1 on any FAIL; each has negative controls
(`T.control(...)`: a perturbed claim the check must reject). A deliberately broken check was confirmed by hand to
give FAIL and rc 1 in every script (scratch copies: Killing constant 8 -> 6, Hom dimension 1 -> 2, image size
/2 -> /3, grade dims 1,3,3,1 -> 1,3,3,2, det(X (x) Y) exponent; each run printed the FAIL line and exited 1).

Standard salvo (all six files, PYTHONDONTWRITEBYTECODE=1):
- mypy `--ignore-missing-imports --follow-imports=silent`, file by file: 0 errors.
- Pyright: 0 errors (run with the default interpreter, where `sage` is not importable, as for the n-lemmas Sage
  scripts; the one targeted ignore per import line is `reportMissingImports`, reason: Sage ships no stubs).
- beartype: `python3 docs/paper/fts/tools/bt_run.py <f>` (Sage's Python): rc 0, stdout byte-identical to the plain
  `sage <f>` run for all six scripts. `SageObj` is a Protocol for the static checkers and Sage's `SageObject` at run
  time, so beartype really checks Sage arguments (it caught one wrong annotation during development: a Clifford
  basis key is a `FrozenBitset`, not a `SageObject`).
- No `Any`; every function annotated. jaxtyping: not applicable (no numpy or torch arrays; all arithmetic is exact
  in QQ, QQ(i), QQ(sqrt 2), QQbar, polynomial rings and GAP).
- No randomness is used (all samples are fixed exact values).

Equivariance and invariance are tested on the Lie algebras; SL(2,C), U(2), SU(2) are connected, so this is
equivalent to the group statements. No Sage result disagrees with a Lean or sympy claim of the papers.

## Findings

F1. Both editions, p. 1 dictionary row "Cl(3,0)" ("two isomorphisms, I -> +-i, differing by Gal(C/R)") and the
Lorentz-section Clifford row (Matrix p. 9-10, Category p. 9): "There are two such isomorphisms, I -> i and I -> -i".
Printed claim: exactly two real-algebra isomorphisms Cl(3,0) -> M2(C). What is true: there are infinitely many;
G phi G^-1 is one for every G in GL(2,C). They fall into exactly two classes, distinguished by I -> i or I -> -i,
each class a torsor under the inner automorphisms PGL(2,C) (Skolem-Noether). The cited Lean theorems prove only
that every isomorphism sends I to +-i (`cat_iso_Ips`) and that two distinct ones exist (`cat_second_iso`); neither
says "exactly two". Evidence: `sage_clifford.py`, check "G phi G^-1 (G non-unitary) is a third real-algebra
isomorphism with I -> +i" (G = [[1,1],[0,1]]); it also fails to carry reversion to the dagger. Severity: minor
(the Remark on invariance uses inner automorphisms correctly); the wording should say "two classes".

F2. Both editions, p. 1 dictionary row "paravectors with <q>_0 > |<q>_1|, mod R>0 <-> Bloch ball P(Herm(2)+)".
Printed: the strict inequality. What is true: the strict condition gives only the open ball (mixed states); the
paper defines P(Herm+) as the closed Klein model with the pure states on its boundary. The Clifford entry should be
<q>_0 >= |<q>_1|, q != 0. Evidence: `sage_clifford.py` bloch_condition: 1/2 (1 + sigma_z) is in Herm+ \ 0 and has
<q>_0 = |<q>_1| = 1/2. Severity: minor.

F3. Matrix p. 9 and Category p. 9, Lorentz section, after the det row: "Isometry group SO+(1,3)." Printed: the
isometry group of (Herm(2), det) is SO+(1,3). What is true: it is O(1,3); SO+(1,3) is its identity component and
the image of SL(2,C). X -> adj X (parity), X -> -X, X -> -adj X (time reversal) and X -> X^T preserve det and are
not in SO+(1,3); together with the identity they meet all four components. Evidence: `sage_groups.py`
isometries(). Severity: minor (state "orientation- and time-orientation-preserving isometries" or "image of
SL(2,C)").

F4. Matrix p. 18 ("Causal automorphisms of Minkowski space are Poincare x| dilations (Zeeman)") and Category p. 17
("Aut(M, <=) = Poincare x| dilations (Zeeman)"). What Zeeman proved [21]: the causal automorphisms are generated by
translations, orthochronous Lorentz maps (parity included) and dilations. The full Poincare group contains time
reversal, which reverses the causal order; the restricted Poincare group misses parity, which preserves it. Either
reading of "Poincare" misstates the theorem: it should be the orthochronous Poincare group R^4 x| O+(1,3) (O^up),
times dilations. Evidence: `sage_groups.py`: parity preserves the future cone, X -> -adj X maps it to the past cone.
Severity: minor (citation used with an imprecise statement; the Lean inclusion part is unaffected).

F5. Machine verification paragraph (Matrix p. 19, Category p. 17-18): "library CalChecks, 1029 theorems and lemmas
in source". At the committed revision the library has 1174 `theorem`/`lemma` declarations; 1029 is the count without
the three CalChecks/StrongCP modules (145), which CalChecks.lean imports. The "589 in the Category modules" and the
list of 14 modules are correct. Evidence: `counts_lean.py`. Severity: minor (stale figure; say "excluding StrongCP"
or update).

F6. Citations (both editions). Neither PDF has a reference list. Seven works are cited by author and year in "Prior
work" (Penrose-Rindler without year or volume). Results used in the text are attributed by name only: standard
(masked) self-attention (no attribution), RoPE, Aharonov-Bohm, CHSH, Tsirelson, Ambrose-Singer, Schild, Nambu-Goto,
Zeeman, Lean, Mathlib, PhysLean. The three companion papers ("On Information Physics", "Born rule paper",
"Schrodinger edge paper") are cited for specific equations and theorems (Eq. 49, Eq. 61, Thm. 6.1, Lemma 4.2)
without any bibliographic data, so those pointers cannot be checked. `docs/paper/fts/references.bib` lists all of
them in IEEE order of first citation (the order is the same in both editions); `check_refs.py`: PASS 23 / FAIL 0.

F7. Citation support (minor, readings). (a) "Right-U(2) invariance is the causality axiom T o U = T" (Matrix p. 11,
Category p. 10): the causality axiom of [6] (and of [7]) states that discarding after any causal process equals
discarding; T o U = T for a unitary U is one instance of it, not the axiom. (b) "Essential uniqueness of
purification: Chiribella-D'Ariano-Perinotti (2010)": [7] posits purification with essential uniqueness as an axiom
for general probabilistic theories; for quantum theory it is a theorem (it is what the paper's
c(K) = c(J) <=> K = JU states), so the citation supports the name, not a proof. (c) "Dagger compact categories ...
Abramsky-Coecke (2004)": [5] introduced them as "strongly compact closed categories"; the name "dagger compact" and
the CPM construction are from Selinger [2]. The joint attribution is acceptable.

No reference in the PDFs has wrong metadata: Baylis 1999 (Birkhauser), Hestenes 1966 (Gordon and Breach),
Abramsky-Coecke 2004 (LICS, pp. 415-425), Selinger 2007 (ENTCS 170), Coecke-Kissinger 2017 (CUP),
Chiribella-D'Ariano-Perinotti 2010 (PRA 81, 062348) were checked against Crossref (Baylis by title search; it has no
DOI there); author names, years and titles as printed agree.

## Not checked here (and why)

- Floating-point or sign claims (concurrence, purity, rapidity identities, the flux/winding integrals, the
  fractional integral semigroup): Arb, sympy and Hypothesis are other agents' tools; Sage was used only for exact
  algebra.
- Tsirelson's bound as a global maximum: checked through the exact identity |b - b'|^2 + |b + b'|^2 = 4 and the
  attained value 2 sqrt 2; the Cauchy-Schwarz step |S| <= |b - b'| + |b + b'| <= 2 sqrt 2 is not machine-checked here.
- Surjectivity of SL(2,C) -> SO+(1,3): only the Lie-algebra isomorphism and the kernel {+-1} are checked (a Lean
  theorem in the paper).
- The slice equivalence for the non-compact case H3 = S/SU(2): only finite test cases (as asked) plus the stabiliser
  and orbit-dimension statements for H3.
- The sympy totals ("104 of 104", "67 of 67", label ranges) and `#print axioms`: sympy and Lean agents.
- mutmut on these scripts: run separately by the mutmut agent on a scratch copy.
