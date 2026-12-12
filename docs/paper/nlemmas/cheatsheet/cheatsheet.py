"""Symbol cheat sheet for 'Critical Infeasibility: n-Lemmas, Higher-Order Obstructions and the One-State Trilemma'."""
import os
from reportlab.lib.pagesizes import letter, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily
# reportlab writes ToUnicode entries for characters above U+FFFF as 5 hex digits; the PDF spec needs UTF-16 (surrogate pairs)
import reportlab.pdfbase.ttfonts as _ttf
_orig_cmap = _ttf.makeToUnicodeCMap
def _cmap_utf16(fontname, subset):
    s = _orig_cmap(fontname, subset)
    for i, v in enumerate(subset):
        if v > 0xFFFF:
            s = s.replace("<%02X> <%04X>" % (i, v), "<%02X> <%s>" % (i, chr(v).encode("utf-16-be").hex().upper()))
    return s
_ttf.makeToUnicodeCMap = _cmap_utf16

F = "/usr/share/fonts/truetype/dejavu/"
for n, f in [("Se", "DejaVuSerif.ttf"), ("SeB", "DejaVuSerif-Bold.ttf"), ("Sa", "DejaVuSans.ttf"), ("SaB", "DejaVuSans-Bold.ttf"), ("Mo", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, F + f))
pdfmetrics.registerFont(TTFont("SeI", "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"))
registerFontFamily("Se", normal="Se", bold="SeB", italic="SeI", boldItalic="SeB")
registerFontFamily("Sa", normal="Sa", bold="SaB", italic="Sa", boldItalic="SaB")
SANS_ONLY = set("ℓℂℍℕℚℝℤ↦⇒∀∃∅∈∉∋∌∎∖∗∘∧∨∪≅⊂⊃⊆⊊⊔⊕⊗⋊⌋△⟨⟩↪∼⊥⊨")
pdfmetrics.registerFont(TTFont("Ma", "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"))
MATH_ONLY = set("ℳℛℰℒℬ")
fx = lambda t: "".join(f'<font name="Sa">{c}</font>' if c in SANS_ONLY else
                       f'<font name="Ma">{c}</font>' if c in MATH_ONLY else c for c in t)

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
S.append(P("For <i>Critical Infeasibility: n-Lemmas, Higher-Order Obstructions and the One-State Trilemma</i> (S. Leizerman, draft of December 12, 2026). "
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
    ["y ∈ Y, y ∉ Y", "y in Y, y not in Y", "y is (is not) an element of the set Y. (Y, Y′ are placeholders on this page only.)", "throughout"],
    ["Y ⊆ Y′, Y ⊊ Y′", "subset, proper subset", "Every element of Y is in Y′; ⊊ adds 'and Y ≠ Y′'.", "throughout"],
    ["∅, |Y|", "empty set, size of Y", "The set with no elements; the number of elements of Y.", "throughout"],
    ["Y ∖ Y′", "Y minus Y′", "Elements of Y that are not in Y′. K ∖ {i} means 'all goals except i'.", "Def 2.2"],
    ["Y × Y′, Y ⊔ Y′", "product, disjoint union", "Pairs (y, y′); the union with the two sides kept apart even if they share elements.", "Def 2.9"],
    ["2<super>K</super>", "power set of K", "All subsets of K, ordered by ⊆.", "§2"],
    ["Y → Y′, y ↦ y′", "a function from Y to Y′; y maps to y′", "A function, and the rule it applies to one element.", "throughout"],
    ["∘", "after", "Composition of functions, written right to left: the right-hand one acts first.", "throughout"],
    ["w ; w′", "w then w′", "Composition of moves left to right: (w;w′)(o) = w′(w(o)).", "Def 5.2"],
    ["iff, ∀, ∃", "if and only if; for all; there exists", "Standard logic.", "throughout"],
    ["[i = j]", "Kronecker symbol", "1 if i = j, else 0.", "§7"],
    ["ℕ ℤ ℚ ℝ ℂ ℍ", "naturals … quaternions", "Natural, integer, rational, real and complex numbers; quaternions.", "throughout"],
    ["ℤ/2", "integers mod 2", "{0, 1} with 1 + 1 = 0: the arithmetic of flipping a bit.", "Prop 2.13, Def 3.2"],
    ["[0,1], {0,1}", "interval; two-element set", "All numbers from 0 to 1; just the two values 0 and 1.", "throughout"],
    ["G†, tr, det, rank, ker", "dagger, trace, determinant, …", "Conjugate transpose; sum of the diagonal; determinant; dimension of the image; vectors sent to 0.", "§3.1"],
    ["‖ψ‖, ⟨ψ, ψ′⟩, arg", "norm, inner product, argument", "Length of a vector; complex dot product; angle of a complex number.", "§3"],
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
    ["⊨<sub>σ</sub>", "satisfies", "The same data as a relation: x ⊨<sub>σ</sub> i iff i ∈ σ(x).", "Def 2.1"],
    ["J ⊆ K", "a goal set", "J is σ-achievable if one single option meets every goal in J.", "Def 2.1"],
    ["F<sub>σ</sub>", "the achievable family", "All achievable goal sets. It is closed under taking subsets (a 'down-set').", "Def 2.1"],
    ["critical infeasibility", "", "(ii) K ∉ F<sub>σ</sub>: nothing gets everything; (iii) K ∖ {i} ∈ F<sub>σ</sub> for each i: dropping any one goal makes it possible.", "Def 2.2"],
    ["n-lemma", "", "|K| = n plus critical infeasibility. Dilemma = 2-lemma, trilemma = 3-lemma.", "Def 2.2"],
    ["Δ<sub>K</sub>, ∂Δ<sub>K</sub>", "simplex, its boundary", "The solid simplex whose faces are all subsets of K; ∂ removes the top face K. An n-lemma is exactly F<sub>σ</sub> = ∂Δ<sub>K</sub>: a hollow triangle for n = 3.", "Lemma 2.5"],
    ["β̃<sub>k</sub>; Hodge Laplacian", "reduced Betti number", "Number of k-dimensional holes (reduced). By the discrete Hodge theorem (Eckmann [3]) the Hodge Laplacian's kernel in degree k has that dimension. An n-lemma (n ≥ 3) has exactly one hole, in degree n − 2; for a trilemma it is the circulation around the triangle. For n = 2 use reduced homology.", "after Lemma 2.5"],
    ["coatom K ∖ {i}", "", "A maximal proper subset: 'everything but i'.", "Lemma 2.5"],
    ["K ∖ σ(x)", "the deficit of x", "What option x fails to deliver.", "Cor 2.6"],
    ["σ ⊗ σ′", "tensor product", "Two problems side by side: options are pairs (x, x′), satisfied goals σ(x) ⊔ σ′(x′).", "Def 2.9"],
    ["F<sub>σ</sub> ∗ F<sub>σ′</sub>", "join", "Simplicial complex with faces J ⊔ J′, J ∈ F<sub>σ</sub>, J′ ∈ F<sub>σ′</sub>. Achievable sets of a tensor product.", "Prop 2.10"],
    ["A, u(a, b)", "strategies, payoff", "A symmetric two-player game: you play a, the partner plays b, and you get u(a, b).", "Def 2.3"],
    ["eff", "efficient", "(a, a) is a Nash equilibrium (no profitable deviation) and pays at least as much as any other such b.", "Def 2.3"],
    ["safe", "safe (maximin)", "a has the best worst case: min<sub>b</sub> u(a, b) is as large as possible.", "Def 2.3"],
    ["σ<sub>u</sub>", "the game's satisfaction map", "Which of {eff, safe} each strategy has. A strategic dilemma: no strategy has both, and each property is held by some strategy.", "Def 2.3"],
    ["u<sub>ab</sub>, d, q", "shorthand; gap; belief", "u<sub>ab</sub> = u(a, b), and likewise u<sub>aa</sub>, u<sub>ba</sub>, u<sub>bb</sub>; d = (u<sub>aa</sub> − u<sub>ba</sub>) + (u<sub>bb</sub> − u<sub>ab</sub>); q = probability the partner plays a. Playing a beats b iff q > (u<sub>bb</sub> − u<sub>ab</sub>)/d.", "Prop 2.11"],
    ["agents", "§2.1 reading", "Each desideratum i ∈ K belongs to an agent; i ∈ σ(x) means agent i accepts outcome x. Same n, K, X, σ as above (X may be infinite in Thm 2.16).", "§2.1"],
    ["clique complex", "", "The largest simplicial complex with a given graph as its edges. For n ≥ 3 an n-lemma's F<sub>σ</sub> is never one: all pairs are compatible but K is not.", "after Prop 2.12"],
    ["ℤ/n, x<sub>i</sub>, υ<sub>i</sub>", "ring; bit; upsilon i (twist)", "Agents sit on a ring; agent i picks a bit x<sub>i</sub> and wants x<sub>i+1</sub> = x<sub>i</sub> + υ<sub>i</sub> (match if υ<sub>i</sub> = 0, differ if 1). An n-lemma iff Συ<sub>i</sub> = 1 (odd number of 'differ' agents): a frustrated plaquette.", "Prop 2.13"],
    ["Acc<sub>i</sub>", "acceptance set", "{x ∈ X : i ∈ σ(x)}, the outcomes agent i accepts. J is achievable iff the Acc<sub>i</sub>, i ∈ J, meet: F<sub>σ</sub> is their nerve.", "Lemma 2.15"],
    ["Acc<sub>i</sub> chain", "Example 2.17", "Interval acceptance sets on ℝ forming an n-lemma for every n: without convexity there is no Helly bound.", "Ex 2.17"],
    ["E, dim E", "outcome space, its dimension", "A finite-dimensional real vector space of outcomes (X = E). With convex Acc<sub>i</sub>, Helly's theorem forces n ≤ dim E + 1; n half-spaces in ℝ<super>n−1</super> attain it.", "Thm 2.16"],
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
    ["S<sub>3</sub>; τ; id", "S three; a permutation", "The 6 ways to reorder 3 things (the symmetries of a triangle); id leaves everything in place.", "Def 3.2"],
    ["(12), (23)", "cycle notation", "Swap positions 1 and 2; swap 2 and 3. They generate S<sub>3</sub>.", "Def 5.2"],
    ["P<sub>τ</sub>", "permutation matrix", "(P<sub>τ</sub>)<sub>τ(j), j</sub> = 1, all other entries 0.", "Fig 2"],
    ["B<sub>3</sub> = (ℤ/2)<super>3</super> ⋊ S<sub>3</sub>", "hyperoctahedral group", "The 48 symmetries of the cube: flip some bits and reorder coordinates. ⋊ (semidirect) means reordering also reorders which bits get flipped.", "Def 3.2"],
    ["(f, τ)·v = v∘τ<super>−1</super> + f", "the action", "Reorder the coordinates of v by τ, then flip the bits marked in f (mod 2).", "Def 3.2"],
    ["|f|; bit flip", "weight", "Number of bits f flips. A bit flip is an element with |f| = 1.", "Def 3.2"],
    ["Stab(·)", "stabiliser", "The group elements that leave a set or function unchanged.", "Prop 3.3"],
    ["V = ℂ<super>{0,1}³</super>", "", "The 8-dimensional space with one basis vector per corner of the cube.", "Prop 3.4"],
    ["Λ<super>•</super>ℂ<super>3</super>, Λ<super>N</super>, ∧", "exterior algebra, degree N, wedge", "The algebra spanned by e<sub>Z</sub> = e<sub>i</sub> ∧ e<sub>j</sub> ∧ … for the elements i &lt; j &lt; … of Z; ∧ is antisymmetric, so e<sub>i</sub> ∧ e<sub>i</sub> = 0.", "Prop 3.4"],
    ["1 ⊕ 3 ⊕ 3* ⊕ 1", "", "How Λ<super>•</super>ℂ<super>3</super> splits under SU(3): trivial, fundamental, dual and trivial again.", "Prop 3.4"],
    ["Hodge star", "", "Λ<super>N</super> → Λ<super>3−N</super>: the algebra version of 'swap met and missing goals'.", "Prop 3.4"],
    ["ψ", "psi", "A unit vector of amplitudes in ℝ<super>3</super> or ℂ<super>3</super>.", "Prop 3.5"],
    ["μ(ψ)", "mu, the moment map", "(|ψ<sub>1</sub>|², |ψ<sub>2</sub>|², |ψ<sub>3</sub>|²): square the amplitudes to get probabilities (Born rule).", "Prop 3.5"],
    ["S², S⁵", "2-sphere, 5-sphere", "Unit vectors in ℝ<super>3</super>, resp. ℂ<super>3</super> = ℝ<super>6</super>.", "Prop 3.5"],
    ["Δ²", "the 2-simplex", "Nonnegative vectors in ℝ<super>3</super> with coordinate sum 1: the triangle of probability triples.", "Prop 3.5"],
    ["maximal torus, ℂP²", "maximal torus; projective plane", "Diagonal (phase-only) SU(3) matrices; unit vectors of ℂ<super>3</super> up to an overall phase.", "Prop 3.5"],
    ["SO(3), SU(3), U(3), SE(3)", "", "Rotations of ℝ<super>3</super>; 3×3 unitary matrices of determinant 1; all 3×3 unitaries; rotations plus translations.", "Prop 3.5"],
    ["SO(3)·e<sub>1</sub>", "orbit of e<sub>1</sub>", "Every vector a rotation can carry e<sub>1</sub> to.", "Prop 3.5"],
    ["φ", "Bargmann phase", "arg(⟨ψ,ψ′⟩⟨ψ′,ψ″⟩⟨ψ″,ψ⟩) for three unit vectors: 0 or π for real vectors, anything for complex ones.", "Prop 3.6"],
]))

S.append(P("§3.1  The SU(3) carrier closure (your J J†)", "h"))
S.append(P("You first wrote this as a source current J and its closure JJ†. The paper writes it as Ψ and G = ΨΨ†, because J, X, "
           "ρ, σ, λ and n already have other jobs in the paper (goal sets, alternatives, rows, the satisfaction map, the "
           "Gell-Mann matrices and the n of n-lemma)."))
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
    ["Bloch ball", "", "2×2 (qubit) states fill a round ball around I/2; 3×3 states do not: I/3 + (1/√3)λ<sub>8</sub> is not a state, I/3 − (1/√3)λ<sub>8</sub> is.", "Prop 3.9"],
]))

S.append(P("§3.2  Inertia and the light cone", "h"))
S.append(tbl([
    ["h ∈ GL(3,ℂ)", "general linear group", "Any invertible 3×3 complex matrix, acting by Ψ ↦ hΨ. Not unitary, so it can stretch as well as rotate.", "§3.2"],
    ["G ↦ hGh†", "congruence", "How such an h changes a closure. Unlike conjugation by a unitary, it can change the trace and eigenvalues.", "§3.2"],
    ["In(G) = (In<sub>+</sub>, In<sub>−</sub>, In<sub>0</sub>)", "inertia", "How many eigenvalues of G are positive, negative, zero.", "Def 3.11"],
    ["Sylvester's law of inertia", "", "Congruence never changes In(G). Here In<sub>+</sub> is the deficit number N: deficits can be mixed and stretched, never removed.", "Prop 3.12"],
    ["Ψ<sub>v</sub>, G<sub>v</sub> = diag(δ(v))", "diagonal carrier, its closure", "The cube corner v written as a diagonal matrix with a 1 for each missing goal.", "Def 3.11"],
    ["rank strata", "", "The sets of semidefinite matrices of rank 0, 1, 2, 3: exactly the orbits of congruence. The corner closure G<sub>v</sub> lies in the stratum of rank N(v).", "Prop 3.12"],
    ["h = diag(h<sub>1</sub>, h<sub>2</sub>, h<sub>3</sub>); ω, ω′", "positive diagonal; two states", "Reweighting: ω<sub>ii</sub> ↦ h<sub>i</sub>²ω<sub>ii</sub>/Σ<sub>j</sub>h<sub>j</sub>²ω<sub>jj</sub>. Zero weights stay zero, and the Born weights of any ω can be moved to those of any ω′ with the same zeros.", "Prop 3.12(d)"],
    ["|K| = 2: Δ¹, SU(2), Herm(2)", "the dilemma case", "For two goals the triangle Δ² becomes the segment Δ¹, SU(3) becomes SU(2), and closures are 2×2 Hermitian matrices Herm(2).", "§3.2"],
    ["SL(2,ℂ)", "", "2×2 complex matrices of determinant 1. Acting by congruence on Herm(2) it is the Lorentz group (twice covered).", "Prop 3.13"],
    ["ζ<sub>0</sub>; <b>ζ</b> = (ζ<sub>1</sub>, ζ<sub>2</sub>, ζ<sub>3</sub>)", "time; space", "Coordinates of a 2×2 Hermitian matrix in the basis {identity, Pauli matrices}; det G = ζ<sub>0</sub>² − |<b>ζ</b>|² is the Minkowski interval.", "Prop 3.9, 3.13"],
    ["light cone; null; timelike", "", "Semidefinite closures fill the cone ζ<sub>0</sub> ≥ |<b>ζ</b>|. Rank one = on its surface (null, like light): a dilemma row. Rank two = inside (timelike). 0 = the tip: resolved.", "Prop 3.13"],
    ["α", "alpha, rapidity", "Size of the boost diag(e<super>α/2</super>, e<super>−α/2</super>); it adds 2α to the log-odds log(G<sub>11</sub>/G<sub>22</sub>) of the two Born weights (when both are nonzero) and leaves G<sub>12</sub> alone.", "Prop 3.13"],
    ["|<b>ζ</b>| ≤ ½; |<b>ζ</b>| = ½", "Bloch ball; Bloch sphere", "The states of a dilemma (trace one, ζ<sub>0</sub> = ½): the slice of the light cone at a fixed time. Pure states form the sphere; the rows are the poles (0, 0, ±½), missing both goals is the centre, and the resolved state (the apex, trace 0) is not a state.", "Prop 3.14"],
    ["ψ<sub>1</sub>/ψ<sub>2</sub>", "Riemann-sphere coordinate", "A pure dilemma state (ψ<sub>1</sub>, ψ<sub>2</sub>) as one complex number (∞ when ψ<sub>2</sub> = 0). The boost multiplies it by e<super>α</super>, fixing the poles 0 and ∞; a general h acts on it by a Möbius transformation.", "Prop 3.14"],
    ["SO<super>+</super>(1,3); double cover", "proper orthochronous Lorentz group", "Lorentz transformations that keep the direction of time and orientation. SL(2,ℂ) → SO<super>+</super>(1,3) is onto with kernel {±1}: each Lorentz transformation comes from exactly two matrices ±h.", "Prop 3.13(b)"],
    ["E<sub>6(−26)</sub>", "E six, minus twenty-six", "The real form of the exceptional Lie group E<sub>6</sub> that preserves the cubic determinant of 3×3 Hermitian octonionic matrices (the compact E<sub>6</sub> does not).", "Prop 3.15"],
]))

S.append(P("§4  Partial satisfaction", "h"))
S.append(tbl([
    ["z ∈ [0,1]<super>3</super>", "degrees of satisfaction", "z<sub>i</sub> = how far goal i is met, from 0 (not at all) to 1 (fully).", "§4"],
    ["z ∨ z′", "join", "Componentwise maximum.", "Def 4.1"],
    ["<b>C</b>", "budget reading", "{z : z<sub>1</sub> + z<sub>2</sub> + z<sub>3</sub> ≤ 2}: a fixed total to share out.", "Def 4.1"],
    ["<b>U</b>", "sacrifice reading", "{z : min<sub>i</sub> z<sub>i</sub> = 0}: some goal must be given up completely.", "Def 4.1"],
    ["ℳ", "mixed reading", "z<sub>1</sub>, z<sub>2</sub> partial, H all-or-nothing, total ≤ 2.", "Def 4.1"],
    ["val(<b>Y</b>)", "value", "sup<sub>z∈<b>Y</b></sub> min<sub>i</sub> z<sub>i</sub> for <b>Y</b> ⊆ [0,1]<super>3</super>: the best level you can guarantee to every goal at once. <b>C</b>: ⅔, <b>U</b>: 0, ℳ: ½.", "Def 4.1"],
    ["sup", "supremum", "Least upper bound (the maximum, when it is attained).", "Def 4.1"],
    ["maximal element", "", "A point of the set that no other point of the set beats in every coordinate.", "Prop 4.2"],
    ["W", "stochastic matrix", "Entries ≥ 0, each column sums to 1: it moves probability around.", "Lemma 4.4"],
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
    ["M<sub>r</sub><super>⊥</super>", "partial-map monoid", "The same, with a blocked set<sub>i</sub> undefined.", "Def 5.3"],
    ["M̃<sub>r</sub><super>⊥</super>", "M-tilde", "The partial-map monoid acting on all 16 states (used in §6).", "Def 6.1"],
    ["J", "Green's relation", "In a monoid M, w J w′ iff MwM = Mw′M: each can be built from the other by composing on both sides.", "Def 5.3"],
    ["idempotent; minimal ideal", "", "A move w with w;w = w; the smallest set of moves closed under composing with anything on either side.", "Table 2"],
]))

S.append(P("§5.1  Continuous models", "h"))
S.append(tbl([
    ["z, y = (1,1,1) − z", "satisfaction, deficits", "Continuous versions of v and δ.", "Def 5.7"],
    ["θ, θ<sub>0</sub>", "guard level", "Continuous version of g, and its starting value.", "Def 5.7"],
    ["κ, β", "kappa, beta", "Rates: κ for resolving goals, β for removing the precondition.", "Def 5.7"],
    ["Γ", "guard factor", "1 − θ if the guard is enforced, 1 if ignored: how much the precondition slows resolution.", "Def 5.7"],
    ["ξ<sub>pre</sub>, ξ<sub>res</sub>", "the two flows", "Vector fields: θ′ = −βθ (remove the precondition) and z<sub>i</sub>′ = κΓy<sub>i</sub> (resolve). ′ means d/dt.", "Def 5.7"],
    ["Model I, Model II", "", "Two one-state dynamics that respect the budget Σz ≤ 2: slowing down near it, or projecting onto it.", "Def 5.7"],
    ["η<sub>i</sub> = y<sub>i</sub>/Σy", "eta, deficit shares", "Fraction of the total deficit that sits on goal i.", "Def 5.7"],
    ["t<sub>*</sub>", "hitting time", "Model II: the first time the trajectory reaches the face Σz = 2.", "Prop 5.8"],
    ["t<sub>pre</sub>, t<sub>res</sub>", "durations", "How long each flow is run.", "Prop 5.9"],
    ["y<sub>i</sub>(0), θ<sub>0</sub>", "initial values", "Initial deficits and initial guard level; y<sub>i</sub> alone is the deficit at the current time.", "Prop 5.8, 5.9"],
    ["z<super>pre;res</super>, z<super>res;pre</super>", "", "Outcome of 'precondition flow, then resolution flow' and of the reverse order.", "Prop 5.9"],
    ["adv<sub>i</sub>", "ordering advantage", "z<sub>i</sub><super>pre;res</super> − z<sub>i</sub><super>res;pre</super>: what you gain on goal i by lifting the precondition first.", "Prop 5.9"],
    ["[ξ<sub>pre</sub>, ξ<sub>res</sub>]", "Lie bracket", "The infinitesimal failure of the two flows to commute; here βκθ(0, y<sub>1</sub>, y<sub>2</sub>, y<sub>3</sub>) in the coordinates (θ, z).", "Prop 5.9"],
]))

S.append(P("§6  Categories of moves", "h"))
S.append(tbl([
    ["o, o′", "states as objects", "Elements of Ω used as objects of the categories below.", "Def 6.1"],
    ["<b>Path</b><sub>r</sub>", "free category", "Objects: the 16 states; arrows: sequences of moves (paths).", "Def 6.1"],
    ["<b>Reach</b><sub>r</sub>", "thin category", "o ≤ o′ iff o′ can be reached from o. It records only reachability.", "Def 6.1"],
    ["<b>Act</b><sub>r</sub>", "action category", "Arrows o → o′ are monoid elements w with w(o) = o′. It records which composite moves are equal.", "Def 6.1"],
    ["w, w̄", "morphisms", "Arrows of <b>Act</b><sub>r</sub>, i.e. monoid elements.", "Def 6.1"],
    ["groupoid; core", "", "A category in which every arrow can be undone; the core keeps only the undoable arrows. Here: the S<sub>3</sub> relabellings.", "Thm 6.2"],
    ["ι", "iota, inclusion", "One-state reachability map ↪ two-state reachability map.", "Thm 6.3"],
    ["fully faithful", "", "Reachability between one-state states is the same in either picture.", "Thm 6.3"],
    ["left / right adjoint", "", "Best approximation from one side: (1,1,1,g) is sent to the nearest one-state state (1,1,0,g).", "Thm 6.3"],
    ["reflection; equivalence", "", "A one-sided best approximation; 'the same up to renaming'.", "Thm 6.3"],
    ["essentially surjective", "", "Every two-state state is equivalent to some one-state state. Fails when the guard is enforced: (1,1,1,1).", "Thm 6.3"],
    ["(ℕ, ≥)", "", "Natural numbers as a category: one arrow from each number to each number not larger than it.", "Prop 6.4"],
    ["Pair<sub>γ</sub>", "pair submonoid", "Generated by pairs of same-name moves in the one- and two-state monoids; |Pair<sub>γ</sub>| − |M̃<sub>(1,γ)</sub><super>⊥</super>| = 87.", "Prop 6.5"],
    ["pre<sub>o</sub>", "", "The arrow pre at the object o.", "Prop 6.6"],
]))

S.append(P("§7  Exterior and Clifford structure", "h"))
S.append(tbl([
    ["Λ(ℝ<super>K</super>), e<sub>Z</sub>", "exterior algebra; blade", "Basis vector e<sub>Z</sub> for each deficit set Z ⊆ K: the cube again, as 8 basis vectors.", "§7"],
    ["c<sub>i</sub>† = e<sub>i</sub> ∧ (·)", "creation", "Adds i to Z (with a sign), or gives 0 if i ∈ Z already. Fermion language: fill orbital i.", "Def 7.1"],
    ["c<sub>i</sub> = e<sub>i</sub> ⌋ (·)", "annihilation, left contraction", "Removes i from Z (with a sign), or gives 0 if i ∉ Z.", "Def 7.1"],
    ["sgn(i, Z)", "the sign", "(−1)<super>#{j ∈ Z : j &lt; i}</super>: the sign for moving e<sub>i</sub> past the smaller indices.", "Def 7.1"],
    ["{T, T′}", "anticommutator", "TT′ + T′T.", "Prop 7.2"],
    ["ê<sub>i</sub> = c<sub>i</sub>† + c<sub>i</sub>", "e-hat, the flip", "Toggles i in Z; ê<sub>i</sub>² = 1. A reversible move made of two one-way moves.", "Def 7.1"],
    ["ē<sub>i</sub> = c<sub>i</sub>† − c<sub>i</sub>", "e-bar", "The other combination; ē<sub>i</sub>² = −1.", "Def 7.1"],
    ["ν<sub>i</sub> = c<sub>i</sub>†c<sub>i</sub>", "nu, number operator", "1 if i ∈ Z, else 0; Σ<sub>i</sub>ν<sub>i</sub> = N.", "Def 7.1"],
    ["Cl(n<sub>+</sub>, n<sub>−</sub>)", "Clifford algebra", "n<sub>+</sub> generators squaring to +1 and n<sub>−</sub> to −1. Lawson–Michelsohn use the opposite sign.", "Prop 7.3"],
    ["Mat<sub>8</sub>(ℝ), Mat<sub>2</sub>(ℂ)", "matrix algebras", "All 8×8 real matrices; all 2×2 complex matrices.", "Prop 7.3"],
    ["ê<sub>K</sub> = ê<sub>1</sub>ê<sub>2</sub>ê<sub>3</sub>", "pseudoscalar", "Central in Cl(3,0), ê<sub>K</sub>² = −1; on deficit sets it is complementation Z ↦ K ∖ Z.", "Prop 7.3"],
    ["△", "symmetric difference", "Z △ {i}: add i if missing, remove it if present.", "Prop 7.2"],
    ["Rel, Set; copairing", "", "The categories of relations and of sets; the map out of a disjoint union defined piece by piece.", "§7"],
    ["½{T, T′}; signature (3,3)", "split form", "The anticommutator as a bilinear form on the c<sub>i</sub>, c<sub>i</sub>†: three directions square to +1 (ê<sub>i</sub>), three to −1 (ē<sub>i</sub>), in every orthogonal basis (Sylvester).", "Prop 7.5"],
    ["Spin<super>+</super>(3,3) ≅ SL(4,ℝ)", "spin group, identity component", "The connected part of the spin group of that form. It acts on the even and odd parts of Λ(ℝ<super>K</super>), 4 dimensions each.", "Prop 7.5"],
    ["Λ²ℝ⁴; Klein correspondence", "two-forms on ℝ⁴", "A 6-dimensional space with the wedge pairing Λ² × Λ² → Λ⁴ℝ⁴ ≅ ℝ, of signature (3,3). SL(4,ℝ) preserves it, which is why SL(4,ℝ) is Spin<super>+</super>(3,3).", "Prop 7.5"],
    ["Λ[Φ], I<sub>Φ</sub>", "exterior face ring; ideal of non-faces", "For a simplicial complex Φ: the exterior algebra with the blades of non-faces set to zero; I<sub>Φ</sub> is the ideal they span.", "Prop 7.4"],
]))

S.append(P("§8  Two games", "h"))
S.append(tbl([
    ["m", "number of players", "m ≥ 2.", "Def 8.1"],
    ["L = {Hare &lt; Boar &lt; Stag}", "effort levels", "Identified with {1, 2, 3}.", "Def 8.1"],
    ["a = (a<sub>1</sub>, …, a<sub>m</sub>) ∈ L<super>m</super>", "profile", "Everyone's chosen level.", "Def 8.1"],
    ["u<sub>i</sub>(a)", "payoff of player i", "3·min<sub>j</sub> a<sub>j</sub> − 2a<sub>i</sub> + 1: paid by the team's weakest effort, charged for your own.", "Def 8.1"],
    ["Dissent, Conform", "", "The two strategies of the conformity game: u = 4, −3, 2, 1.", "Def 8.2"],
    ["(L, min)", "", "Levels under 'take the lower': a commutative idempotent monoid, unit Stag, absorbing Hare.", "Prop 8.3"],
    ["k; χ", "current level; chi", "Everyone is at level k; χ = probability that all m − 1 others step up. Stepping up pays iff χ > ⅔.", "Prop 8.4"],
    ["p, p*<sub>m</sub>", "probability; threshold", "Each partner steps up independently with probability p; worth it iff p > p*<sub>m</sub> = (⅔)<super>1/(m−1)</super>.", "Cor 8.5"],
    ["7q − 3, q + 1", "expected payoffs", "Of Dissent and of Conform, against a partner who dissents with probability q.", "Fig 16"],
]))

S.append(P("Appendix C  A walkabout through colour (exploratory)", "h"))
S.append(tbl([
    ["N<sub>c</sub>", "number of colours", "N<sub>c</sub> ≥ 2; SU(N<sub>c</sub>) acts on ℂ<super>N<sub>c</sub></super>. Quark colour has N<sub>c</sub> = 3. (Not N, which is the deficit number.)", "App C"],
    ["<b>N</b><sub>c</sub>, <b>N</b><sub>c</sub>*; <b>3</b>, <b>8</b>, …", "fundamental, its dual; irreps by dimension", "A quark carries <b>N</b><sub>c</sub>, an antiquark <b>N</b><sub>c</sub>*. <b>3</b> ⊗ <b>3</b> ⊗ <b>3</b> = <b>1</b> ⊕ <b>8</b> ⊕ <b>8</b> ⊕ <b>10</b>.", "Prop C.2"],
    ["ε; ε̂", "Levi-Civita symbol; the singlet", "ε<sub>ijk</sub> = sign of the permutation (i, j, k); ε̂ = ε/√6, the normalised colour-neutral three-quark state.", "Prop C.2, C.5"],
    ["ℛ", "script R, realisable sets", "Any family of subsets of K, not necessarily closed under taking subsets.", "Def C.1"],
    ["critically collectively feasible", "", "K ∈ ℛ but no nonempty proper subset is: the whole succeeds, every part fails. The mirror image of an n-lemma.", "Def C.1"],
    ["ch(i); k<sub>+</sub>, k<sub>−</sub>", "centre charge; numbers of quarks and antiquarks", "ch = 1 for a quark, −1 for an antiquark, in ℤ/N<sub>c</sub>. A singlet exists iff k<sub>+</sub> ≡ k<sub>−</sub> mod N<sub>c</sub>. Minimal neutral clusters: a quark–antiquark pair, N<sub>c</sub> quarks, N<sub>c</sub> antiquarks.", "Prop C.3"],
    ["Davenport constant", "", "Longest minimal zero-sum sequence in a group; for ℤ/N<sub>c</sub> it is N<sub>c</sub>. The colour counterpart of Helly's bound.", "after Prop C.3, Rem C.6"],
    ["symmetric / antisymmetric constraint", "exchange parity", "A slot swap τ acts on a vector x by +1 or −1. Two swaps can share x only with equal signs; pairwise compatible ⇒ all compatible, so never an n-lemma for n ≥ 3.", "Prop C.4"],
    ["c<sub>12</sub>, c<sub>23</sub>, c<sub>13</sub>", "exchange constraints", "Constraints on the swaps (12), (23), (13) in the example after Prop C.4.", "after Prop C.4"],
    ["<b>Sys</b>; (K, ℰ)", "set systems", "Objects: a finite K and a family ℰ of its subsets; morphisms f : K → K′ with f(R) ∈ ℰ′ for every R ∈ ℰ.", "Open question, App C"],
    ["ord(ℒ); Conv<sub>d</sub>, Zs<sub>Υ</sub>", "order of a class; convex and zero-sum classes", "ord is the largest |K| of a critical member of the class ℒ. Conv<sub>d</sub>: from convex acceptance sets in ℝ<super>d</super>, ord = d + 1. Zs<sub>Υ</sub>: zero-sum families in a finite abelian group Υ, ord = Dav(Υ).", "Open question, App C"],
    ["Ψ<sub>•j</sub>; det G", "column j; squared volume", "det(ΨΨ†) = |det Ψ|² = 6|⟨ε̂|Ψ<sub>•1</sub>⊗Ψ<sub>•2</sub>⊗Ψ<sub>•3</sub>⟩|². Rank G is not particle number.", "Prop C.5"],
]))

S.append(P("Appendix Oy  The Minyan Game (semi-satirical)", "h"))
S.append(tbl([
    ["Ag, m; O", "agents; possible objections", "A finite nonempty set Ag of m agents (m as for players in §8; n stays the n-lemma order); O is the set objections are drawn from (finite in Ex Oy.4).", "Def Oy.1"],
    ["s<sub>t</sub> = (Obj<sub>t</sub>, Res<sub>t</sub>, con<sub>t</sub>)", "state of deliberation", "Objections on record and already considered (both finite subsets of O), and whether the agents agree (con<sub>t</sub> = 1).", "Def Oy.1"],
    ["Con<sub>t</sub>, Exh<sub>t</sub>", "consensus; exhaustiveness", "con<sub>t</sub> = 1; every objection on record has been considered (Obj<sub>t</sub> ⊆ Res<sub>t</sub>).", "Def Oy.1"],
    ["generation axiom", "", "The record never shrinks, and every consensus is followed by a new objection not yet considered.", "Def Oy.1"],
    ["v, Dep", "verdicts, copying", "Static records: v gives each agent's verdict, Dep ⊆ Ag × Ag says who copies whom. Con, Ind, Exh are the three desiderata.", "Ex Oy.4"],
    ["minyan", "", "Realisable sets are those with at least ten members; a group is critically collectively feasible iff it has exactly ten.", "Prop Oy.5"],
    ["teiku; x<sub>∞</sub>", "'let it stand'; Elijah's alternative", "An unresolved question; an alternative satisfying every desideratum, which by Prop 2.8 resolves every n-lemma.", "Rem Oy.6"],
    ["#{u &lt; t : Con<sub>u</sub>}", "consensus count", "Number of times before t with consensus (Lean consensusCount); |Obj<sub>t</sub>| ≥ |Obj<sub>0</sub>| + this.", "Prop Oy.2"],
]))

S.append(P("One symbol, one meaning", "h"))
S.append(P("No letter names two different objects in the paper. Bound variables (indices i, j, k; strategies a, b, c; a profile a; "
           "a state o; a function value) are local to the statement that introduces them. Group and algebra names such as "
           "S<sub>3</sub>, U(3), SO(3), Cl(3,3), Mat<sub>8</sub>(ℝ) and E<sub>6(−26)</sub> are fixed names, not variables. "
           "Where two symbols share a base letter, a decoration tells them apart, as listed below."))
S.append(tbl([
    ["e<sub>i</sub>, e<sub>Z</sub>; ê<sub>i</sub>, ē<sub>i</sub>, ê<sub>K</sub>", "", "Basis vector and blade; the flip c<sub>i</sub>† + c<sub>i</sub>, the other combination c<sub>i</sub>† − c<sub>i</sub>, the pseudoscalar ê<sub>1</sub>ê<sub>2</sub>ê<sub>3</sub>.", "Def 3.1, Def 7.1, Prop 7.3"],
    ["β; β\u0303<sub>k</sub>", "", "Precondition rate; reduced Betti number.", "Def 5.7; §2"],
    ["δ(v); Δ<sub>K</sub>, Δ²", "", "Deficit vector; simplices.", "Def 3.1; §2, Prop 3.5"],
    ["ψ; Ψ", "", "Unit vector of amplitudes; carrier matrix.", "Prop 3.5; Def 3.7"],
    ["ω; Ω, Ω<sub>s</sub>", "", "State (density matrix); the sets of discrete states.", "Def 3.7; Def 5.1"],
    ["σ; Σ", "", "Satisfaction map; summation.", "Def 2.1"],
    ["Acc<sub>i</sub>; <b>Act</b><sub>r</sub>", "", "Acceptance set of agent i; the action category.", "Lemma 2.15; Def 6.1"],
    ["ζ<sub>0</sub>; <b>ζ</b>", "", "Time and space coordinates of a 2×2 Hermitian matrix.", "Prop 3.13"],
    ["M<sub>r</sub>, M<sub>r</sub><super>⊥</super>, M̃<sub>r</sub><super>⊥</super>; ℳ", "", "Total-map, partial-map and all-16-state monoids; the mixed reading.", "Def 5.3, 6.1; Def 4.1"],
    ["F<sub>σ</sub>; ‖·‖<sub>F</sub>", "", "Achievable family; Frobenius norm.", "Def 2.1; Prop 3.8"],
    ["t; t<sub>*</sub>, t<sub>pre</sub>, t<sub>res</sub>", "", "Time; hitting time; durations of the two flows.", "§4–5"],
    ["ξ<sub>pre</sub>, ξ<sub>res</sub>", "", "The precondition and resolution vector fields.", "Def 5.7"],
    ["V; V<sub>1</sub>, V<sub>2</sub>", "", "The 8-dimensional space of Prop 3.4; two quadratic spaces in Prop 7.4.", "Prop 3.4; Prop 7.4"],
    ["u; u<sub>ab</sub>; u<sub>i</sub>", "", "Payoff of a symmetric game; its shorthand; the payoff of player i in the m-player game (for m = 2, u<sub>1</sub> = u).", "Def 2.3; Prop 2.11; Def 8.1"],
], head=("Symbols", "", "Meanings", "")))

S.append(P("Lean names you will see in tags", "h"))
S.append(tbl([
    ["Achievable, IsNLemmaOf n σ", "", "Def 2.1, Def 2.2. In Lean the desiderata are called D, not K.", "NLemma.lean"],
    ["no_singlet, det_singlet, CritFeasible, critFeasible_classify, exch_pairwise_all, exch_not_nlemma, det_closure", "", "Prop C.2, Def C.1, Prop C.3(b), Prop C.4, Prop C.5(a). Lean writes N for N<sub>c</sub>.", "Colour.lean"],
    ["lower_order_blind, ringσ, ring_isNLemma_iff, achievable_iff_nerve, helly_nlemma_bound, halfσ_isNLemmaOf", "", "Prop 2.12, Prop 2.13 (ringσ υ is σ; agents are Fin n, bits ZMod 2), Lemma 2.15 ({x | i ∈ σ x} is Acc<sub>i</sub>), Thm 2.16 (halfσ d: agents Option (Fin d), none is the sum constraint; n = d + 1).", "Agents.lean"],
    ["σGame, uConf, pay, T", "", "Def 2.3, Def 8.2, Def 8.1 (pay is u<sub>i</sub>; T is the Lean name of Table 4, unrelated to t).", "Games.lean"],
    ["Gen, step, P, t01, t12", "", "Def 5.2. Lean writes P for pre, and t01, t12 for the swaps (12), (23); indices start at 0. Lean multiplies maps right to left (the opposite of the paper's w;w′), which changes none of the counts.", "Trilemma.lean, Binary.lean"],
    ["Pset, Qset", "", "The readings <b>C</b> and <b>U</b> of Def 4.1.", "Partial.lean"],
    ["rank_one_diag, weyl_permutes_diag, rhoPlus8_not_psd", "", "Prop 3.8(b), (c), Prop 3.9. 'rho' in the Lean name is the state ω.", "SU3Closure.lean"],
    ["encode, congr_rank, N_congr_invariant, herm2_det, diag_congr_entry", "", "Def 3.11 (G<sub>v</sub>, for |K| = 3), Prop 3.12(a), (b), Prop 3.13(a), (c). diag_congr_entry: (hGh†)<sub>ij</sub> = h<sub>i</sub>h<sub>j</sub>G<sub>ij</sub> for real diagonal h.", "Inertia.lean"],
    ["G3, toSym, card_isometries, stabSub_equiv_S3", "", "B<sub>3</sub> as a group; its embedding in the permutations of the cube; the 48 Hamming isometries; the stabiliser ≅ S<sub>3</sub>.", "Symmetry.lean"],
    ["μ (mu), muP, face2, herm2 ζ", "", "The moment map; the same map on ℂP²; the face Σv = 2; the 2×2 Hermitian matrix with coordinates ζ.", "LinAlg.lean, LinAlg2.lean"],
    ["Cong, dcong, born", "", "Congruence G ↦ hGh†; congruence by a diagonal h; Born weights diag(ω).", "LinAlg2.lean"],
    ["bloch_ball, bloch_sphere, bloch_north, bloch_south, bloch_centre, apex_of_trace_zero, boost_dilation", "", "Prop 3.14: ball and sphere at ζ<sub>0</sub> = ½, poles, centre, the apex has no state, the boost multiplies ψ<sub>1</sub>/ψ<sub>2</sub> by e<super>α</super>.", "LinAlg2.lean"],
    ["paper_double_cover, toRestrictedPaper", "", "Prop 3.13(b): SL(2,ℂ) onto SO<super>+</super>(1,3) on the paper's ζ, kernel {±1}. Uses Physlib (PhysLean).", "LorentzCover.lean"],
    ["Stoch n, unitsEquivS3", "", "The monoid of n×n stochastic matrices; its unit group ≅ S<sub>3</sub> for n = 3 (Lemma 4.4).", "StochUnits.lean"],
    ["Ω r, genMap, genMapP, M r, MP r, Jsetoid, Kset", "", "Table 2: states, total and partial moves, the monoids M<sub>r</sub> and M<sub>r</sub><super>⊥</super>, the relation J, the minimal ideal. Counts are proved by kernel-checked certificates.", "MonoidCertCore.lean, MonoidCounts_*.lean"],
    ["thetaP, yR, delta, ξ fields", "", "Prop 5.9: the closed-form flows, the ordering advantage adv<sub>i</sub>, the Lie bracket.", "Flows.lean"],
    ["F, projT, tcone, IsSol, Ysol, T", "", "Prop 5.8, Model II: the projected field, the tangent cone, a solution, the explicit solution, the first hitting time t<sub>*</sub> of the face.", "FlowsModelII.lean"],
    ["GenFunctor, E γ", "", "Prop 6.5: a would-be same-name functor (shown impossible); the submonoid Pair<sub>γ</sub> of same-name pairs, |Pair<sub>γ</sub>| − |M̃| = 87.", "Clash.lean, ClashCount.lean"],
    ["cdag, c, ehat, f, nu, Lmul, Q33, Q30, lmul30, pseudo", "", "Section 7: c<sub>i</sub>†, c<sub>i</sub>, ê<sub>i</sub>, ē<sub>i</sub>, ν<sub>i</sub> as 8×8 matrices; left Clifford multiplication; the forms of Cl(3,3) and Cl(3,0); Cl(3,0) → Mat<sub>8</sub>(ℝ); the pseudoscalar ê<sub>K</sub>.", "Clifford.lean, Clifford2.lean"],
    ["L1hollow, L1full, circ", "", "Hodge Laplacians of the hollow and filled triangle; the circulation.", "Hodge.lean"],
], head=("Lean name", "", "Paper object", "File")))

def foot(c, d):
    c.saveState(); c.setFont("Se", 7.5); c.setFillColor(INK2)
    c.drawString(0.5 * inch, 0.35 * inch, "Symbol cheat sheet · Critical Infeasibility: n-Lemmas, Higher-Order Obstructions and the One-State Trilemma")
    c.drawRightString(PAGE[0] - 0.5 * inch, 0.35 * inch, str(d.page)); c.restoreState()

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "symbol_cheatsheet.pdf")
doc = SimpleDocTemplate(out, pagesize=PAGE, leftMargin=0.5 * inch, rightMargin=0.5 * inch, topMargin=0.5 * inch,
                        bottomMargin=0.6 * inch, title="Symbol cheat sheet: Critical Infeasibility", author="Sam Leizerman")
doc.build(S, onFirstPage=foot, onLaterPages=foot)
print(out)
