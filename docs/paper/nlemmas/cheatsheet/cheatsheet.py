"""Symbol cheat sheet for 'Critical Infeasibility: n-Lemmas and the One-State Trilemma'."""
import os
from reportlab.lib.pagesizes import letter, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily

F = "/usr/share/fonts/truetype/dejavu/"
for n, f in [("Se", "DejaVuSerif.ttf"), ("SeB", "DejaVuSerif-Bold.ttf"), ("Sa", "DejaVuSans.ttf"), ("SaB", "DejaVuSans-Bold.ttf"), ("Mo", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, F + f))
pdfmetrics.registerFont(TTFont("SeI", "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"))
registerFontFamily("Se", normal="Se", bold="SeB", italic="SeI", boldItalic="SeB")
registerFontFamily("Sa", normal="Sa", bold="SaB", italic="Sa", boldItalic="SaB")
SANS_ONLY = set("ℓℂℍℕℚℝℤ↦⇒∀∃∅∈∉∋∌∎∖∗∘∧∨∪≅⊂⊃⊆⊊⊔⊕⊗⋊⌋△⟨⟩↪∼")
fx = lambda t: "".join(f'<font name="Sa">{c}</font>' if c in SANS_ONLY else c for c in t)

INK, INK2, ACC = colors.HexColor("#111111"), colors.HexColor("#555555"), colors.HexColor("#3b6ea8")
st = {
    "title": ParagraphStyle("t", fontName="SeB", fontSize=16, leading=20, textColor=INK, spaceAfter=2),
    "sub": ParagraphStyle("s", fontName="Se", fontSize=9.5, leading=12.5, textColor=INK2, spaceAfter=8),
    "h": ParagraphStyle("h", fontName="SeB", fontSize=11.5, leading=14, textColor=ACC, spaceBefore=8, spaceAfter=3),
    "p": ParagraphStyle("p", fontName="Se", fontSize=8.8, leading=11.8, textColor=INK, spaceAfter=4),
    "c": ParagraphStyle("c", fontName="Se", fontSize=8.2, leading=10.4, textColor=INK),
    "cs": ParagraphStyle("cs", fontName="SeB", fontSize=8.6, leading=10.6, textColor=INK),
    "ch": ParagraphStyle("ch", fontName="SaB", fontSize=7.8, leading=9.6, textColor=colors.white),
}
P = lambda t, s="p": Paragraph(fx(t), st[s])
PAGE = landscape(letter); W = PAGE[0] - 1.0 * inch
CW = [1.55 * inch, 1.45 * inch, W - 1.55 * inch - 1.45 * inch - 1.05 * inch, 1.05 * inch]

def tbl(rows, head=("Symbol", "Say it as", "What it means", "Where")):
    data = [[P(h, "ch") for h in head]] + [[P(r[0], "cs"), P(r[1], "c"), P(r[2], "c"), P(r[3], "c")] for r in rows]
    t = Table(data, colWidths=CW, repeatRows=1)
    sty = [("BACKGROUND", (0, 0), (-1, 0), ACC), ("VALIGN", (0, 0), (-1, -1), "TOP"),
           ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#cccccc")),
           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    for i in range(1, len(data)):
        if i % 2 == 0: sty.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f4f6f9")))
    t.setStyle(TableStyle(sty)); return t

S = []
S.append(P("Symbol cheat sheet", "title"))
S.append(P("For <i>Critical Infeasibility: n-Lemmas and the One-State Trilemma</i> (S. Leizerman, draft of December 12, 2026). "
           "Symbols are grouped by the section that introduces them. 'What it means' gives the definition and, where it helps, "
           "what it amounts to in plain terms. 'Where' gives the first place the symbol is defined.", "sub"))

S.append(P("How to read the paper in one minute", "h"))
S.append(P("<b>The objects.</b> A list of options X, a list of goals K, and a table σ saying which goals each option meets. "
           "An <b>n-lemma</b> is the case where no option meets all n goals but, for every goal, some option meets all the others "
           "(§2). <b>The poster</b> is a 3-lemma with goals S, D, H and three one-state rows. Each row misses exactly one goal, and the "
           "two-state option misses none. §3 writes each option as a corner of a cube of bits and asks what symmetries the problem "
           "really has (answer: the 6 relabellings, S<sub>3</sub>). §3.1 does the same one level up, in SU(3) quantum language. §4 asks what "
           "'partly satisfied' could mean. §5 turns options into states and policy steps into moves, most of which cannot be undone. "
           "§6 repackages §5 as categories. §7 shows the cube is the state space of three fermions. §8 checks two games against "
           "the definition. Each result carries a tag: <b>[Lean: name]</b> means machine-checked in Lean 4; <b>[Computation: file]</b> "
           "means checked by exhaustive enumeration or exact algebra in that script; untagged results are proved in the text."))

S.append(P("0  General notation", "h"))
S.append(tbl([
    ["x ∈ A, x ∉ A", "x in A, x not in A", "x is (is not) an element of the set A.", "throughout"],
    ["A ⊆ B, A ⊊ B", "subset, proper subset", "Every element of A is in B; ⊊ adds 'and A ≠ B'.", "throughout"],
    ["∅, |A|", "empty set, size of A", "The set with no elements; the number of elements of A.", "throughout"],
    ["A ∖ B", "A minus B", "Elements of A that are not in B. K ∖ {i} means 'all goals except i'.", "Def 2.2"],
    ["A × B, A ⊔ B", "product, disjoint union", "Pairs (a, b); the union with the two sides kept apart even if they share elements.", "Def 2.9"],
    ["2<super>K</super>", "power set of K", "All subsets of K, ordered by ⊆.", "§2"],
    ["f : A → B, a ↦ b", "f from A to B; a maps to b", "A function, and the rule it applies to one element.", "throughout"],
    ["f ∘ g", "f after g", "Composition: do g first, then f.", "throughout"],
    ["a ; b", "a then b", "Composition of moves left to right: (a;b)(x) = b(a(x)).", "Def 5.2"],
    ["iff, ∀, ∃", "if and only if; for all; there exists", "Standard logic.", "throughout"],
    ["[i = j]", "Kronecker symbol", "1 if i = j, else 0.", "§7"],
    ["ℕ ℤ ℚ ℝ ℂ ℍ", "naturals … quaternions", "Natural, integer, rational, real and complex numbers; quaternions.", "throughout"],
    ["ℤ/2", "integers mod 2", "{0, 1} with 1 + 1 = 0: the arithmetic of flipping a bit.", "Def 3.2"],
    ["[0,1], {0,1}", "interval; two-element set", "All numbers from 0 to 1; just the two values 0 and 1.", "throughout"],
    ["M†, tr, det, rank, ker", "dagger, trace, determinant, …", "Conjugate transpose; sum of the diagonal; determinant; dimension of the image; vectors sent to 0.", "§3.1"],
    ["‖ψ‖, ⟨a, b⟩, arg", "norm, inner product, argument", "Length of a vector; complex dot product; angle of a complex number.", "§3"],
    ["≅", "isomorphic to", "Same structure, possibly with different names for the parts.", "throughout"],
    ["⊕, ⊗, ⊗̂", "direct sum, tensor, graded tensor", "Ways of combining vector spaces or algebras; ⊗̂ keeps track of signs from odd elements.", "§3, §7"],
    ["∎", "end of proof", "", "throughout"],
]))

S.append(P("§2  n-Lemmas", "h"))
S.append(tbl([
    ["X", "the alternatives", "A finite set of options on the table. Poster: the three one-state rows (plus 'two states' in the resolved version).", "Def 2.1"],
    ["K", "the desiderata", "A finite set of goals. From §3 on, K = {S, D, H}.", "Def 2.1"],
    ["n", "n", "The number of desiderata, n = |K| ≥ 2. Used for nothing else.", "Def 2.2"],
    ["σ : X → 2<super>K</super>", "sigma, the satisfaction map", "σ(x) is the set of goals that option x meets. This table is the whole input.", "Def 2.1"],
    ["R<sub>σ</sub>", "the satisfaction relation", "The same data as a relation: x R<sub>σ</sub> i iff i ∈ σ(x).", "Def 2.1"],
    ["J ⊆ K", "a goal set", "J is σ-achievable if one single option meets every goal in J.", "Def 2.1"],
    ["F<sub>σ</sub>", "the achievable family", "All achievable goal sets. It is closed under taking subsets (a 'down-set').", "Def 2.1"],
    ["critical infeasibility", "", "(ii) K ∉ F<sub>σ</sub>: nothing gets everything; (iii) K ∖ {i} ∈ F<sub>σ</sub> for each i: dropping any one goal makes it possible.", "Def 2.2"],
    ["n-lemma", "", "|K| = n plus critical infeasibility. Dilemma = 2-lemma, trilemma = 3-lemma.", "Def 2.2"],
    ["Δ<sub>K</sub>, ∂Δ<sub>K</sub>", "simplex, its boundary", "The solid simplex whose faces are all subsets of K; ∂ removes the top face K. An n-lemma is exactly F<sub>σ</sub> = ∂Δ<sub>K</sub>: a hollow triangle for n = 3.", "Lemma 2.5"],
    ["coatom K ∖ {i}", "", "A maximal proper subset: 'everything but i'.", "Lemma 2.5"],
    ["K ∖ σ(x)", "the deficit of x", "What option x fails to deliver.", "Cor 2.6"],
    ["σ ⊗ σ′", "tensor product", "Two problems side by side: options are pairs (x, x′), satisfied goals σ(x) ⊔ σ′(x′).", "Def 2.9"],
    ["F ∗ F′", "join", "Simplicial complex with faces J ⊔ J′, J ∈ F, J′ ∈ F′. Achievable sets of a tensor product.", "Prop 2.10"],
    ["A, u(a, b)", "strategies, payoff", "A symmetric two-player game: you play a, the partner plays b, and you get u(a, b).", "Def 2.3"],
    ["eff", "efficient", "(a, a) is a Nash equilibrium (no profitable deviation) and pays at least as much as any other such b.", "Def 2.3"],
    ["safe", "safe (maximin)", "a has the best worst case: min<sub>b</sub> u(a, b) is as large as possible.", "Def 2.3"],
    ["σ<sub>u</sub>", "the game's satisfaction map", "Which of {eff, safe} each strategy has. A strategic dilemma: no strategy has both, and each property is held by some strategy.", "Def 2.3"],
    ["u<sub>xy</sub>, d, q", "shorthand; gap; belief", "u<sub>xy</sub> = u(x, y); d = (u<sub>aa</sub> − u<sub>ba</sub>) + (u<sub>bb</sub> − u<sub>ab</sub>); q = probability the partner plays a. Playing a beats b iff q > (u<sub>bb</sub> − u<sub>ab</sub>)/d.", "Prop 2.11"],
]))

S.append(P("§3  The cube and its symmetries", "h"))
S.append(tbl([
    ["S, D, H", "the poster's goals", "Jewish self-determination and security; democracy; no crimes against humanity. Also indices 1, 2, 3.", "§1, §3"],
    ["v(x) ∈ {0,1}<super>3</super>", "satisfaction vector", "v<sub>i</sub> = 1 iff option x meets goal i. A corner of the cube.", "Def 3.1"],
    ["δ(v) = (1,1,1) − v", "deficit vector", "1 exactly where a goal is missing.", "Def 3.1"],
    ["Z(v)", "deficit set", "{i : v<sub>i</sub> = 0}: the set of missing goals.", "Def 3.1"],
    ["N(v)", "deficit number", "|Z(v)|: how many goals are missing. N = 0 only at (1,1,1).", "Def 3.1"],
    ["ρ<sub>1</sub>, ρ<sub>2</sub>, ρ<sub>3</sub>", "rho one, two, three", "The poster's rows (0,1,1), (1,0,1), (1,1,0); row i misses exactly goal i.", "Def 3.1"],
    ["R", "the rows", "{ρ<sub>1</sub>, ρ<sub>2</sub>, ρ<sub>3</sub>}.", "Prop 3.3"],
    ["(1,1,1)", "the two-state vertex", "Every goal met.", "Def 3.1"],
    ["e<sub>i</sub>", "e i", "The i-th standard basis vector; δ(ρ<sub>i</sub>) = e<sub>i</sub>.", "Def 3.1"],
    ["S<sub>3</sub>; π, τ; id", "S three; permutations", "The 6 ways to reorder 3 things (the symmetries of a triangle); id leaves everything in place.", "Prop 3.3"],
    ["(12), (23)", "cycle notation", "Swap positions 1 and 2; swap 2 and 3. They generate S<sub>3</sub>.", "Def 5.2"],
    ["P<sub>π</sub>", "permutation matrix", "(P<sub>π</sub>)<sub>π(j), j</sub> = 1, all other entries 0.", "Fig 2"],
    ["B<sub>3</sub> = (ℤ/2)<super>3</super> ⋊ S<sub>3</sub>", "hyperoctahedral group", "The 48 symmetries of the cube: flip some bits and reorder coordinates. ⋊ (semidirect) means reordering also reorders which bits get flipped.", "Def 3.2"],
    ["(f, π)·v = v∘π<super>−1</super> + f", "the action", "Reorder the coordinates of v by π, then flip the bits marked in f (mod 2).", "Def 3.2"],
    ["|f|; bit flip", "weight", "Number of bits f flips. A bit flip is an element with |f| = 1.", "Def 3.2"],
    ["Stab(·)", "stabiliser", "The group elements that leave a set or function unchanged.", "Prop 3.3"],
    ["V = ℂ<super>{0,1}³</super>", "", "The 8-dimensional space with one basis vector per corner of the cube.", "Rem 3.4"],
    ["Λ<super>•</super>ℂ<super>3</super>, Λ<super>k</super>, ∧", "exterior algebra, degree k, wedge", "The algebra spanned by e<sub>Z</sub> = e<sub>i</sub> ∧ e<sub>j</sub> ∧ … for the elements i &lt; j &lt; … of Z; ∧ is antisymmetric, so e<sub>i</sub> ∧ e<sub>i</sub> = 0.", "Rem 3.4"],
    ["1 ⊕ 3 ⊕ 3* ⊕ 1", "", "How Λ<super>•</super>ℂ<super>3</super> splits under SU(3): trivial, fundamental, dual and trivial again.", "Rem 3.4"],
    ["Hodge star", "", "Λ<super>k</super> → Λ<super>3−k</super>: the algebra version of 'swap met and missing goals'.", "Rem 3.4"],
    ["ψ", "psi", "A unit vector of amplitudes in ℝ<super>3</super> or ℂ<super>3</super>.", "Prop 3.5"],
    ["μ(ψ)", "mu, the moment map", "(|ψ<sub>1</sub>|², |ψ<sub>2</sub>|², |ψ<sub>3</sub>|²): square the amplitudes to get probabilities (Born rule).", "Prop 3.5"],
    ["S², S⁵", "2-sphere, 5-sphere", "Unit vectors in ℝ<super>3</super>, resp. ℂ<super>3</super> = ℝ<super>6</super>.", "Prop 3.5"],
    ["Δ²", "the 2-simplex", "{d ≥ 0 : d<sub>1</sub> + d<sub>2</sub> + d<sub>3</sub> = 1}: the triangle of probability triples.", "Prop 3.5"],
    ["T², ℂP²", "maximal torus; projective plane", "Diagonal (phase-only) SU(3) matrices; unit vectors of ℂ<super>3</super> up to an overall phase.", "Prop 3.5"],
    ["SO(3), SU(3), U(3), SE(3)", "", "Rotations of ℝ<super>3</super>; 3×3 unitary matrices of determinant 1; all 3×3 unitaries; rotations plus translations.", "Prop 3.5"],
    ["SO(3)·e<sub>1</sub>", "orbit of e<sub>1</sub>", "Every vector a rotation can carry e<sub>1</sub> to.", "Prop 3.5"],
    ["φ", "Bargmann phase", "arg(⟨a,b⟩⟨b,c⟩⟨c,a⟩) for three unit vectors: 0 or π for real vectors, anything for complex ones.", "Rem 3.6"],
]))

S.append(P("§3.1  The SU(3) carrier closure (your J J†)", "h"))
S.append(P("You first wrote this as a source current J and its closure JJ†. The paper writes it as Ψ and G = ΨΨ†, because J, X, "
           "ρ, σ, λ and n already have other jobs in the paper (achievable sets, alternatives, rows, the satisfaction map, the flow "
           "rate and the n of n-lemma)."))
S.append(tbl([
    ["Ψ ∈ ℂ<super>3×ℓ</super>", "Psi, the carrier", "Your J: a complex matrix with one row per goal S, D, H and ℓ columns.", "Def 3.7"],
    ["ℓ", "ell", "Number of columns of Ψ (number of independent sources).", "Def 3.7"],
    ["G = ΨΨ†", "G, the closure", "Your JJ†: the Gram matrix, a 3×3 Hermitian positive semidefinite matrix.", "Def 3.7"],
    ["Herm(3)", "", "3×3 Hermitian matrices (equal to their own dagger).", "Def 3.7"],
    ["ω = G / tr G", "omega, the state", "The density matrix: G rescaled to trace 1.", "Def 3.7"],
    ["diag(ω)", "Born weights", "(ω<sub>11</sub>, ω<sub>22</sub>, ω<sub>33</sub>) ∈ Δ²: the probabilities you can observe. For ℓ = 1 they equal μ.", "Def 3.7"],
    ["Π<sub>i</sub> = e<sub>i</sub>e<sub>i</sub>†", "projector", "Picks out coordinate i; the probability of outcome i is tr(Π<sub>i</sub>G)/tr G.", "§3.1"],
    ["h ∈ SU(3)", "", "Acts on carriers by Ψ ↦ hΨ, hence on closures by G ↦ hGh†.", "Def 3.7"],
    ["h′ ∈ U(ℓ)", "", "Acts on the right, Ψ ↦ Ψh′; it does not change G (so it changes nothing observable).", "Prop 3.8"],
    ["‖Ψ‖<sub>F</sub>", "Frobenius norm", "√(Σ|Ψ<sub>ij</sub>|²); its square is tr G, the total squared deficit.", "Prop 3.8"],
    ["Weyl group", "", "The part of SU(3) that permutes coordinates: S<sub>3</sub> again. The only part that moves Born weights to Born weights.", "Prop 3.8"],
    ["I/3", "maximally mixed state", "The only state SU(3) fixes; Born weights (⅓, ⅓, ⅓).", "Prop 3.8"],
    ["positive semidefinite", "PSD", "All eigenvalues ≥ 0. Required of every state.", "Prop 3.8"],
    ["λ<sub>1</sub>, …, λ<sub>8</sub>", "Gell-Mann matrices", "The 8 standard generators of SU(3); the qutrit analogue of the Pauli matrices.", "Prop 3.9"],
    ["ζ ∈ ℝ<super>8</super>", "zeta, Bloch vector", "Coordinates of a state: ω(ζ) = I/3 + (1/√3) Σ<sub>a</sub> ζ<sub>a</sub>λ<sub>a</sub>.", "Prop 3.9"],
    ["Bloch ball", "", "For 2×2 (qubit) states the allowed ζ fill a round ball; for 3×3 they do not.", "Prop 3.9"],
]))

S.append(P("§3.2  Inertia and the light cone", "h"))
S.append(tbl([
    ["h ∈ GL(3,ℂ)", "general linear group", "Any invertible 3×3 complex matrix, acting by Ψ ↦ hΨ. Not unitary, so it can stretch as well as rotate.", "§3.2"],
    ["G ↦ hGh†", "congruence", "How such an h changes a closure. Unlike conjugation by a unitary, it can change the trace and eigenvalues.", "§3.2"],
    ["In(G) = (In<sub>+</sub>, In<sub>−</sub>, In<sub>0</sub>)", "inertia", "How many eigenvalues of G are positive, negative, zero.", "Def 3.11"],
    ["Sylvester's law of inertia", "", "Congruence never changes In(G). Here In<sub>+</sub> is the deficit number N: deficits can be mixed and stretched, never removed.", "Prop 3.12"],
    ["Ψ<sub>v</sub>, G<sub>v</sub> = diag(δ(v))", "diagonal carrier, its closure", "The cube corner v written as a diagonal matrix with a 1 for each missing goal.", "Def 3.11"],
    ["rank strata", "", "The sets of semidefinite matrices of rank 0, 1, 2, 3: exactly the orbits of congruence. The corner closure G<sub>v</sub> lies in the stratum of rank N(v).", "Prop 3.12"],
    ["h = diag(h<sub>1</sub>, h<sub>2</sub>, h<sub>3</sub>); ω, ω′", "positive diagonal; two Born-weight vectors", "Reweighting: ω<sub>i</sub> ↦ h<sub>i</sub>²ω<sub>i</sub>/Σ<sub>j</sub>h<sub>j</sub>²ω<sub>j</sub>. Zero weights stay zero, and any ω can be moved to any ω′ with the same zeros.", "Prop 3.12(d)"],
    ["|K| = 2: Δ¹, SU(2), Herm(2)", "the dilemma case", "For two goals the triangle Δ² becomes the segment Δ¹, SU(3) becomes SU(2), and closures are 2×2 Hermitian matrices Herm(2).", "§3.2"],
    ["SL(2,ℂ)", "", "2×2 complex matrices of determinant 1. Acting by congruence on Herm(2) it is the Lorentz group (twice covered).", "Prop 3.13"],
    ["ζ<sub>0</sub>; ζ<sub>1</sub>, ζ<sub>2</sub>, ζ<sub>3</sub>", "time; space", "Coordinates of a 2×2 Hermitian matrix; det G = ζ<sub>0</sub>² − |ζ|² is the Minkowski interval.", "Prop 3.13"],
    ["light cone; null; timelike", "", "Semidefinite closures fill the cone ζ<sub>0</sub> ≥ |ζ|. Rank one = on its surface (null, like light): a dilemma row. Rank two = inside (timelike). 0 = the tip: resolved.", "Prop 3.13"],
    ["α", "alpha, rapidity", "Size of the boost diag(e<super>α/2</super>, e<super>−α/2</super>); it adds 2α to the log-odds log(G<sub>11</sub>/G<sub>22</sub>) of the two Born weights (when both are nonzero) and leaves G<sub>12</sub> alone.", "Prop 3.13"],
    ["SO<super>+</super>(1,3); double cover", "proper orthochronous Lorentz group", "Lorentz transformations that keep the direction of time and orientation. SL(2,ℂ) → SO<super>+</super>(1,3) is onto with kernel {±1}: each Lorentz transformation comes from exactly two matrices ±h.", "Prop 3.13(b)"],
    ["E<sub>6(−26)</sub>", "E six, minus twenty-six", "The real form of the exceptional Lie group E<sub>6</sub> that preserves the cubic determinant of 3×3 Hermitian octonionic matrices (the compact E<sub>6</sub> does not).", "Rem 3.14"],
    ["β<sub>k</sub>; Hodge Laplacian", "Betti number", "Number of k-dimensional holes. By the discrete Hodge theorem (Eckmann [1]) the Hodge Laplacian's kernel in degree k has that dimension. An n-lemma (n ≥ 3) has exactly one hole, in degree n − 2; for a trilemma it is the circulation around the triangle. For n = 2 use reduced homology.", "after Lemma 2.5"],
]))

S.append(P("§4  Partial satisfaction", "h"))
S.append(tbl([
    ["z ∈ [0,1]<super>3</super>", "degrees of satisfaction", "z<sub>i</sub> = how far goal i is met, from 0 (not at all) to 1 (fully).", "§4"],
    ["z ∨ z′", "join", "Componentwise maximum.", "Def 4.1"],
    ["C", "budget reading", "{z : z<sub>1</sub> + z<sub>2</sub> + z<sub>3</sub> ≤ 2}: a fixed total to share out.", "Def 4.1"],
    ["U", "sacrifice reading", "{z : min<sub>i</sub> z<sub>i</sub> = 0}: some goal must be given up completely.", "Def 4.1"],
    ["M", "mixed reading", "z<sub>1</sub>, z<sub>2</sub> partial, H all-or-nothing, total ≤ 2.", "Def 4.1"],
    ["val(Y)", "value", "sup<sub>z∈Y</sub> min<sub>i</sub> z<sub>i</sub>: the best level you can guarantee to every goal at once. C: ⅔, U: 0, M: ½.", "Def 4.1"],
    ["sup", "supremum", "Least upper bound (the maximum, when it is attained).", "Def 4.1"],
    ["maximal element", "", "A point of the set that no other point of the set beats in every coordinate.", "Prop 4.2"],
    ["B", "stochastic matrix", "Entries ≥ 0, each column sums to 1: it moves probability around.", "Lemma 4.4"],
    ["Q, exp(tQ)", "Markov generator; the process", "Off-diagonal entries ≥ 0 and columns summing to 0; exp(tQ) runs the process for time t.", "Lemma 4.4"],
]))

S.append(P("§5  Moves and monoids", "h"))
S.append(tbl([
    ["Ω = {0,1}<super>3</super> × {0,1}", "Omega, the states", "Pairs (v, g): a cube corner plus the guard bit.", "Def 5.1"],
    ["g", "guard bit", "g = 1: the precondition (an ongoing violation that must be stopped first) is in force.", "Def 5.1"],
    ["Ω<sub>1</sub>, Ω<sub>2</sub>", "one-state, two-state", "Ω<sub>1</sub>: states with N ≥ 1 (14 states); Ω<sub>2</sub> = Ω (16 states).", "Def 5.1"],
    ["r = (s, γ)", "regime", "s ∈ {1, 2}: one- or two-state; γ ∈ {ignored, enforced}: whether the guard blocks resolving.", "Def 5.1"],
    ["clr<sub>i</sub>", "clear i", "Sacrifice goal i: v<sub>i</sub> becomes 0.", "Def 5.2"],
    ["set<sub>i</sub>", "set i", "Resolve goal i: v<sub>i</sub> becomes 1, only if the guard allows and the result stays in Ω<sub>s</sub>; otherwise 'blocked'.", "Def 5.2"],
    ["pre", "precondition", "Meet the precondition: g becomes 0.", "Def 5.2"],
    ["τ ∈ S<sub>3</sub>", "relabel", "Reorder the goals.", "Def 5.2"],
    ["v[i ↦ 0]", "", "v with coordinate i replaced by 0.", "Def 5.2"],
    ["monoid", "", "Moves that compose associatively, with a do-nothing move; undoing is not required. Its <i>units</i> are the moves that can be undone.", "Def 5.3"],
    ["M<sub>r</sub>", "total-map monoid", "All composites of moves, with a blocked set<sub>i</sub> doing nothing.", "Def 5.3"],
    ["M<sub>r</sub><super>∂</super>", "partial-map monoid", "The same, with a blocked set<sub>i</sub> undefined.", "Def 5.3"],
    ["M̃<sub>r</sub><super>∂</super>", "M-tilde", "The partial-map monoid acting on all 16 states (used in §6).", "Def 6.1"],
    ["∼ (Green's J)", "J-equivalent", "f ∼ h iff M<super>1</super>fM<super>1</super> = M<super>1</super>hM<super>1</super>: each can be built from the other by composing on both sides.", "Def 5.3"],
    ["idempotent; minimal ideal", "", "A move e with e;e = e; the smallest set of moves closed under composing with anything on either side.", "Table 2"],
]))

S.append(P("§5.1  Continuous models", "h"))
S.append(tbl([
    ["z, y = (1,1,1) − z", "satisfaction, deficits", "Continuous versions of v and δ.", "Def 5.7"],
    ["θ, θ<sub>0</sub>", "guard level", "Continuous version of g, and its starting value.", "Def 5.7"],
    ["κ, β", "kappa, beta", "Rates: κ for resolving goals, β for removing the precondition.", "Def 5.7"],
    ["Γ", "guard factor", "1 − θ if the guard is enforced, 1 if ignored: how much the precondition slows resolution.", "Def 5.7"],
    ["ξ<sub>P</sub>, ξ<sub>R</sub>", "the two flows", "Vector fields: θ′ = −βθ (remove the precondition) and z<sub>i</sub>′ = κΓy<sub>i</sub> (resolve). ′ means d/dt.", "Def 5.7"],
    ["Model I, Model II", "", "Two one-state dynamics that respect the budget Σz ≤ 2: slowing down near it, or projecting onto it.", "Def 5.7"],
    ["η<sub>i</sub> = y<sub>i</sub>/Σy", "eta, deficit shares", "Fraction of the total deficit that sits on goal i.", "Def 5.7"],
    ["t<sub>P</sub>, t<sub>R</sub>", "durations", "How long each flow is run.", "Prop 5.9"],
    ["z<super>PR</super>, z<super>RP</super>", "", "Outcome of 'P then R' and of 'R then P'.", "Prop 5.9"],
    ["Δ<sub>i</sub>", "ordering advantage", "z<sub>i</sub><super>PR</super> − z<sub>i</sub><super>RP</super>: what you gain on goal i by lifting the precondition first.", "Prop 5.9"],
    ["[ξ<sub>P</sub>, ξ<sub>R</sub>]", "Lie bracket", "The infinitesimal failure of the two flows to commute.", "Prop 5.9"],
    ["∂/∂z<sub>i</sub>; O(3)", "partial derivative; third order", "The direction of increasing z<sub>i</sub>; terms of total degree ≥ 3 in the small quantities.", "Prop 5.9"],
]))

S.append(P("§6  Categories of moves", "h"))
S.append(tbl([
    ["F<sub>r</sub>", "free category", "Objects: the 16 states; arrows: sequences of moves (paths).", "Def 6.1"],
    ["T<sub>r</sub>", "thin category", "x ≤ y iff y can be reached from x. It records only reachability.", "Def 6.1"],
    ["A<sub>r</sub>", "action category", "Arrows x → y are monoid elements w with w(x) = y. It records which composite moves are equal.", "Def 6.1"],
    ["w, w̄", "morphisms", "Arrows of A<sub>r</sub>.", "Def 6.1"],
    ["groupoid; core", "", "A category in which every arrow can be undone; the core keeps only the undoable arrows. Here: the S<sub>3</sub> relabellings.", "Thm 6.2"],
    ["ι", "iota, inclusion", "One-state reachability map ↪ two-state reachability map.", "Thm 6.3"],
    ["fully faithful", "", "Reachability between one-state states is the same in either picture.", "Thm 6.3"],
    ["left / right adjoint", "", "Best approximation from one side: (1,1,1,g) is sent to the nearest one-state state (1,1,0,g).", "Thm 6.3"],
    ["reflection; equivalence", "", "A one-sided best approximation; 'the same up to renaming'.", "Thm 6.3"],
    ["essentially surjective", "", "Every two-state state is equivalent to some one-state state. Fails when the guard is enforced: (1,1,1,1).", "Thm 6.3"],
    ["(ℕ, ≥)", "", "Natural numbers as a category: one arrow m → n whenever m ≥ n.", "Prop 6.4"],
    ["E", "pair submonoid", "Generated by pairs of same-name moves in the one- and two-state monoids; |E| − |M̃<sub>(1,γ)</sub><super>∂</super>| = 87.", "Prop 6.5"],
    ["pre<sub>x</sub>", "", "The arrow pre at the object x.", "Prop 6.6"],
]))

S.append(P("§7  Exterior and Clifford structure", "h"))
S.append(tbl([
    ["Λ(ℝ<super>K</super>), e<sub>Z</sub>", "exterior algebra; blade", "Basis vector e<sub>Z</sub> for each deficit set Z ⊆ K: the cube again, as 8 basis vectors.", "§7"],
    ["c<sub>i</sub>† = e<sub>i</sub> ∧ (·)", "creation", "Adds i to Z (with a sign), or gives 0 if i ∈ Z already. Fermion language: fill orbital i.", "Def 7.1"],
    ["c<sub>i</sub> = e<sub>i</sub> ⌋ (·)", "annihilation, left contraction", "Removes i from Z (with a sign), or gives 0 if i ∉ Z.", "Def 7.1"],
    ["ε", "epsilon, the sign", "(−1)<super>#{z ∈ Z : z &lt; i}</super>: the sign for moving e<sub>i</sub> past the smaller indices.", "Def 7.1"],
    ["{a, b}", "anticommutator", "ab + ba.", "Prop 7.2"],
    ["ê<sub>i</sub> = c<sub>i</sub>† + c<sub>i</sub>", "e-hat, the flip", "Toggles i in Z; ê<sub>i</sub>² = 1. A reversible move made of two one-way moves.", "Def 7.1"],
    ["f<sub>i</sub> = c<sub>i</sub>† − c<sub>i</sub>", "", "The other combination; f<sub>i</sub>² = −1.", "Def 7.1"],
    ["ν<sub>i</sub> = c<sub>i</sub>†c<sub>i</sub>", "nu, number operator", "1 if i ∈ Z, else 0; Σ<sub>i</sub>ν<sub>i</sub> = N.", "Def 7.1"],
    ["Cl(p, q)", "Clifford algebra", "p generators squaring to +1 and q to −1. Lawson–Michelsohn use the opposite sign.", "Prop 7.3"],
    ["M<sub>8</sub>(ℝ), M<sub>2</sub>(ℂ)", "matrix algebras", "All 8×8 real matrices; all 2×2 complex matrices.", "Prop 7.3"],
    ["I = ê<sub>1</sub>ê<sub>2</sub>ê<sub>3</sub>", "pseudoscalar", "Central, I² = −1; on deficit sets it is complementation Z ↦ K ∖ Z.", "Prop 7.3"],
    ["△", "symmetric difference", "Z △ {i}: add i if missing, remove it if present.", "Prop 7.2"],
    ["Rel, Set; copairing", "", "The categories of relations and of sets; the map out of a disjoint union defined piece by piece.", "§7"],
    ["½{a, b}; signature (3,3)", "split form", "The anticommutator as a bilinear form on the c<sub>i</sub>, c<sub>i</sub>†: three directions square to +1 (ê<sub>i</sub>), three to −1 (f<sub>i</sub>), in every orthogonal basis (Sylvester).", "Rem 7.5"],
    ["Spin<super>+</super>(3,3) ≅ SL(4,ℝ)", "spin group, identity component", "The connected part of the spin group of that form. It acts on the even and odd parts of Λ(ℝ<super>K</super>), 4 dimensions each.", "Rem 7.5"],
    ["Λ²ℝ⁴; Klein correspondence", "two-forms on ℝ⁴", "A 6-dimensional space with the pairing (a, b) ↦ a ∧ b ∈ Λ⁴ℝ⁴ ≅ ℝ, of signature (3,3). SL(4,ℝ) preserves it, which is why SL(4,ℝ) is Spin<super>+</super>(3,3).", "Rem 7.5"],
    ["Λ[F], I<sub>σ</sub>", "exterior face ring; its ideal", "Λ(ℝ<super>K</super>) with the non-achievable blades set to zero; I<sub>σ</sub> is the ideal they span.", "Rem 7.4"],
]))

S.append(P("§8  Two games", "h"))
S.append(tbl([
    ["m", "number of players", "m ≥ 2.", "Def 8.1"],
    ["L = {Hare &lt; Boar &lt; Stag}", "effort levels", "Identified with {1, 2, 3}.", "Def 8.1"],
    ["x ∈ L<super>m</super>", "profile", "Everyone's chosen level.", "Def 8.1"],
    ["π<sub>i</sub>(x)", "payoff of player i", "3·min<sub>j</sub> x<sub>j</sub> − 2x<sub>i</sub> + 1: paid by the team's weakest effort, charged for your own.", "Def 8.1"],
    ["Dissent, Conform", "", "The two strategies of the conformity game: u = 4, −3, 2, 1.", "Def 8.2"],
    ["(L, min)", "", "Levels under 'take the lower': a commutative idempotent monoid, unit Stag, absorbing Hare.", "Prop 8.3"],
    ["k; χ", "current level; chi", "Everyone is at level k; χ = probability that all m − 1 others step up. Stepping up pays iff χ > ⅔.", "Prop 8.4"],
    ["p, p*<sub>m</sub>", "probability; threshold", "Each partner steps up independently with probability p; worth it iff p > p*<sub>m</sub> = (⅔)<super>1/(m−1)</super>.", "Cor 8.5"],
    ["W, xᵀWx", "payoff matrix; mean payoff", "The matrix of Table 4; mean payoff when the population mix is x. Minimum 4/3.", "Fig 15"],
    ["U<sub>Dissent</sub>, U<sub>Conform</sub>", "expected payoffs", "7q − 3 and q + 1, given that the partner dissents with probability q.", "Fig 16"],
]))

S.append(P("Same letter, different jobs", "h"))
S.append(P("Bound variables (i, j, x, t, a, b, …) are reused locally, as is normal. The paper also still reuses a few letters "
           "for different global objects; context tells them apart, but these are the places to be careful."))
S.append(tbl([
    ["I", "", "Identity matrix (Lemma 4.4, Prop 3.8); pseudoscalar ê<sub>1</sub>ê<sub>2</sub>ê<sub>3</sub> (Prop 7.3); I<sub>σ</sub> the face-ring ideal (Rem 7.4).", ""],
    ["J", "", "A goal set J ⊆ K (§2); Green's J-relation, written ∼ (§5). The carrier is Ψ, not J.", ""],
    ["U", "", "Sacrifice reading (§4); unitary groups U(3), U(ℓ) (§3); expected payoff U<sub>Dissent</sub> (Fig 16).", ""],
    ["M", "", "Mixed reading (§4); monoids M<sub>r</sub> (§5); matrix algebras M<sub>8</sub>(ℝ), M<sub>2</sub>(ℂ) (§7).", ""],
    ["g", "", "Guard bit (§5); a group element of B<sub>3</sub> in the proof of Prop 3.3.", ""],
    ["π", "", "A permutation (§3); payoff π<sub>i</sub> (Def 8.1).", ""],
    ["Δ", "", "Simplex Δ<sub>K</sub>, triangle Δ² (§2–3); ordering advantage Δ<sub>i</sub> (Prop 5.9).", ""],
    ["∂", "", "Boundary ∂Δ<sub>K</sub> (§2); partial-map monoid M<super>∂</super> (§5); partial derivative ∂/∂z<sub>i</sub> (Prop 5.9).", ""],
    ["d, s", "", "d: simplex coordinate (Prop 3.5), payoff gap (Prop 2.11), coordinate in (s, d, 1) (Prop 4.2). s: regime (§5), coordinate in (s, d, 1).", ""],
    ["h", "", "Group element in SU(3), U(ℓ) (as h′), GL(3,ℂ) or SL(2,ℂ) (§3.1–3.2); also a bound variable in Green's relation f ∼ h (§5).", ""],
    ["β", "", "Betti number β<sub>k</sub> (after Lemma 2.5, always with a subscript); precondition rate β (§5.1, no subscript).", ""],
    ["ζ", "", "Bloch vector ζ ∈ ℝ⁸ (Prop 3.9); Minkowski coordinates ζ<sub>0</sub> and ζ ∈ ℝ³ (Prop 3.13). The 2×2 coordinates are the same Pauli coordinates.", ""],
    ["q", "", "Belief that the partner plays a (Prop 2.11), dissent probability (Fig 16). Not used for Born weights, which are ω, ω′.", ""],
    ["k, t", "", "k: exterior degree Λ<super>k</super> (Rem 3.4), level (Prop 8.4). t: diagonal unitary (Prop 3.5), translation (Rem 3.6), time (§4–5).", ""],
], head=("Letter", "", "Meanings", "")))

S.append(P("Lean names you will see in tags", "h"))
S.append(tbl([
    ["Achievable, IsNLemmaOf n σ", "", "Def 2.1, Def 2.2. In Lean the desiderata are called D, not K.", "NLemma.lean"],
    ["σGame, uConf, pay, T", "", "Def 2.3, Def 8.2, Def 8.1.", "Games.lean"],
    ["Gen, step, P, t01, t12", "", "Def 5.2. Lean writes P for pre, and t01, t12 for the swaps (12), (23); indices start at 0. Lean multiplies maps right to left (the opposite of the paper's a;b), which changes none of the counts.", "Trilemma.lean, Binary.lean"],
    ["Pset, Qset", "", "The readings C and U of Def 4.1.", "Partial.lean"],
    ["rank_one_diag, weyl_permutes_diag, rhoPlus8_not_psd", "", "Prop 3.8(b), (c), Prop 3.9. 'rho' in the Lean name is the state ω.", "SU3Closure.lean"],
    ["encode, congr_rank, N_congr_invariant, herm2_det, diag_congr_entry", "", "Def 3.11 (G<sub>v</sub>, for |K| = 3), Prop 3.12(a), (b), Prop 3.13(a), (c). diag_congr_entry: (hGh†)<sub>ij</sub> = h<sub>i</sub>h<sub>j</sub>G<sub>ij</sub> for real diagonal h.", "Inertia.lean"],
    ["G3, toSym, card_isometries, stabSub_equiv_S3", "", "B<sub>3</sub> as a group; its embedding in the permutations of the cube; the 48 Hamming isometries; the stabiliser ≅ S<sub>3</sub>.", "Symmetry.lean"],
    ["μ (mu), muP, face2, herm2 ζ", "", "The moment map; the same map on ℂP²; the face Σv = 2; the 2×2 Hermitian matrix with coordinates ζ.", "LinAlg.lean, LinAlg2.lean"],
    ["Cong, dcong, born", "", "Congruence G ↦ hGh†; congruence by a diagonal h; Born weights ω.", "LinAlg2.lean"],
    ["paper_double_cover, toRestrictedPaper", "", "Prop 3.13(b): SL(2,ℂ) onto SO<super>+</super>(1,3) on the paper's ζ, kernel {±1}. Uses Physlib (PhysLean).", "LorentzCover.lean"],
    ["Stoch n, unitsEquivS3", "", "The monoid of n×n stochastic matrices; its unit group ≅ S<sub>3</sub> for n = 3 (Lemma 4.4).", "StochUnits.lean"],
    ["Ω r, genMap, genMapP, M r, MP r, Jsetoid, Kset", "", "Table 2: states, total and partial moves, the monoids M<sub>r</sub> and M<sub>r</sub><super>∂</super>, the J-relation, the minimal ideal. Counts are proved by kernel-checked certificates.", "MonoidCertCore.lean, MonoidCounts_*.lean"],
    ["thetaP, yR, Δ (delta), ξ fields", "", "Prop 5.9: the closed-form flows, the ordering advantage, the Lie bracket.", "Flows.lean"],
    ["F, projT, tcone, IsSol, Ysol, T", "", "Prop 5.8, Model II: the projected field, the tangent cone, a solution, the explicit solution, the first hitting time of the face.", "FlowsModelII.lean"],
    ["GenFunctor, E γ", "", "Prop 6.5: a would-be same-name functor (shown impossible); the submonoid of same-name pairs, |E| − |M̃| = 87.", "Clash.lean, ClashCount.lean"],
    ["cdag, c, ehat, f, nu, Lmul, Q33, Q30, lmul30, pseudo", "", "Section 7: c<sub>i</sub>†, c<sub>i</sub>, ê<sub>i</sub>, f<sub>i</sub>, ν<sub>i</sub> as 8×8 matrices; left Clifford multiplication; the forms of Cl(3,3) and Cl(3,0); Cl(3,0) → M<sub>8</sub>(ℝ); the pseudoscalar I.", "Clifford.lean, Clifford2.lean"],
    ["L1hollow, L1full, circ", "", "Hodge Laplacians of the hollow and filled triangle; the circulation.", "Hodge.lean"],
], head=("Lean name", "", "Paper object", "File")))

def foot(c, d):
    c.saveState(); c.setFont("Se", 7.5); c.setFillColor(INK2)
    c.drawString(0.5 * inch, 0.35 * inch, "Symbol cheat sheet · Critical Infeasibility: n-Lemmas and the One-State Trilemma")
    c.drawRightString(PAGE[0] - 0.5 * inch, 0.35 * inch, str(d.page)); c.restoreState()

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "symbol_cheatsheet.pdf")
doc = SimpleDocTemplate(out, pagesize=PAGE, leftMargin=0.5 * inch, rightMargin=0.5 * inch, topMargin=0.5 * inch,
                        bottomMargin=0.6 * inch, title="Symbol cheat sheet: Critical Infeasibility", author="Sam Leizerman")
doc.build(S, onFirstPage=foot, onLaterPages=foot)
print(out)
