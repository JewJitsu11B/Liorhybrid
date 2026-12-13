"""Build nlemmas_paper.pdf: n-lemmas, the one-state trilemma, and their algebraic models.
Structure follows the usual layout of compositional-game-theory papers (LICS style):
Abstract; 1 Introduction (contributions, structure); 2 core definitions with examples and
lemmas; 3-8 development; 9 Conclusions and further work; References; Appendices."""
import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, KeepTogether, CondPageBreak)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus.tableofcontents import TableOfContents
import re as _re
from reportlab.lib.enums import TA_JUSTIFY, TA_RIGHT, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from PIL import Image as PILImage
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

D = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(D, "figs")
F = "/usr/share/fonts/truetype/dejavu/"; LIB = "/usr/share/fonts/truetype/liberation/"
for n, f in [("Se", "DejaVuSerif.ttf"), ("SeB", "DejaVuSerif-Bold.ttf"), ("Sa", "DejaVuSans.ttf"),
             ("SaB", "DejaVuSans-Bold.ttf"), ("Mo", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, F + f))
ITAL = None
for cand in [F + "DejaVuSerif-Italic.ttf", LIB + "LiberationSerif-Italic.ttf", LIB + "LiberationSans-Italic.ttf"]:
    if os.path.exists(cand):
        pdfmetrics.registerFont(TTFont("SeI", cand)); ITAL = "SeI"; break
registerFontFamily("Se", normal="Se", bold="SeB", italic=ITAL or "Se", boldItalic="SeB")
registerFontFamily("Sa", normal="Sa", bold="SaB", italic="Sa", boldItalic="SaB")

INK, INK2 = colors.HexColor("#111111"), colors.HexColor("#555555")
RULE = colors.HexColor("#999999"); LIGHT = colors.HexColor("#f4f4f4")
base = dict(fontName="Se", textColor=INK)
st = {
    "title": ParagraphStyle("t", fontName="SeB", fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=6, textColor=INK),
    "auth": ParagraphStyle("a", fontName="Se", fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=14, textColor=INK2),
    "abs": ParagraphStyle("ab", fontSize=9, leading=12.5, alignment=TA_JUSTIFY, leftIndent=28, rightIndent=28, spaceAfter=10, **base),
    "h1": ParagraphStyle("h1", fontName="SeB", fontSize=12.5, leading=16, spaceBefore=12, spaceAfter=5, textColor=INK),
    "h2": ParagraphStyle("h2", fontName="SeB", fontSize=10.5, leading=13, spaceBefore=8, spaceAfter=3, textColor=INK),
    "p": ParagraphStyle("p", fontSize=9.6, leading=13.4, alignment=TA_JUSTIFY, spaceAfter=5, **base),
    "env": ParagraphStyle("env", fontSize=9.6, leading=13.4, alignment=TA_JUSTIFY, spaceAfter=5, leftIndent=0, **base),
    "li": ParagraphStyle("li", fontSize=9.6, leading=13.4, alignment=TA_JUSTIFY, spaceAfter=2, leftIndent=16, bulletIndent=4, **base),
    "cap": ParagraphStyle("c", fontName="Se", fontSize=8.3, leading=11, textColor=INK2, alignment=TA_JUSTIFY, spaceAfter=9),
    "cell": ParagraphStyle("cell", fontName="Se", fontSize=8.2, leading=10.4, textColor=INK),
    "cells": ParagraphStyle("cells", fontName="Se", fontSize=7.4, leading=9.2, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="SeB", fontSize=8.2, leading=10.4, textColor=INK),
    "cellbs": ParagraphStyle("cellbs", fontName="SeB", fontSize=7.4, leading=9.2, textColor=INK),
    "ref": ParagraphStyle("ref", fontSize=8.8, leading=11.8, leftIndent=22, firstLineIndent=-22, spaceAfter=3, **base),
    "elib": ParagraphStyle("elib", fontName="Sa", fontSize=8.6, leading=11.8, textColor=INK, spaceAfter=2),
    "epi": ParagraphStyle("epi", fontName="SeI", fontSize=9, leading=12.6, alignment=TA_JUSTIFY, leftIndent=110, spaceAfter=4, textColor=INK2),
    "epioy": ParagraphStyle("epioy", fontName="SeI", fontSize=9, leading=12.6, alignment=TA_JUSTIFY, leftIndent=110, spaceAfter=2, textColor=INK2),
    "epia": ParagraphStyle("epia", fontName="Se", fontSize=8.6, leading=12, alignment=TA_RIGHT, spaceAfter=10, textColor=INK2),
    "eli": ParagraphStyle("e", fontName="Se", fontSize=9.4, leading=13, alignment=TA_JUSTIFY, spaceAfter=6, textColor=INK),
}
W = letter[0] - 1.6 * inch
SANS_ONLY = set("ℓℂℍℕℚℝℤ↦⇒∀∃∅∈∉∋∌∎∖∗∘∧∨∪≅⊂⊃⊆⊊⊔⊕⊗⋊⌋△⟨⟩⊥⊨⋂⋯")
pdfmetrics.registerFont(TTFont("Ma", "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"))
MATH_ONLY = set("ℳℛℰℒℬ")  # script and fraktur letters (FreeSerif)
def fx(t):
    return "".join(f'<font name="Sa">{c}</font>' if c in SANS_ONLY else
                   f'<font name="Ma">{c}</font>' if c in MATH_ONLY else c for c in t)
P = lambda t, s="p": Paragraph(fx(t), st[s])
def M(t):  # monospace Lean/script name
    return f'<font name="Mo" size="8.2">{t}</font>'
MI1, MI2 = M("modelI_ratio_const'"), M("modelI_share_const'")

def env(kind, num, body, name=None, tag=None):
    """Numbered environment. tag = status: Lean names, script, or 'proof below'."""
    head = f"<b>{kind} {num}</b>"
    if name: head += f" ({name})"
    head += "."
    t = f"{head} {body}"
    if tag: t += f" <font color='#555555'>[{tag}]</font>"
    return P(t, "env")
def proof(body):
    return P(f"<i>Proof.</i> {body} ∎", "env")
def li(items, bullet="•"):
    return [Paragraph(fx(x), st["li"], bulletText=bullet) for x in items]

def eli(title, text):
    """Informal explainer box (no claims)."""
    t = Table([[[P(f"<b>In plain words: {title}.</b> <font color='#666666' size='7.5'>(informal; no claims)</font>", "elib"),
                 P(text, "elib")]]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f6fa")),
                           ("LINEBEFORE", (0, 0), (0, -1), 2, colors.HexColor("#3b6ea8")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return KeepTogether([Spacer(1, 3), t, Spacer(1, 7)])

FIGN = [0]
def fig(name, width=W, cap=""):
    FIGN[0] += 1
    im = PILImage.open(f"{FIG}/{name}.png"); h = width * im.height / im.width
    return KeepTogether([Image(f"{FIG}/{name}.png", width=width, height=h),
                         P(f"<b>Figure {FIGN[0]}.</b> {cap}", "cap")])
TABN = [0]
def table(rows, widths, cap=None, pad=2.5, small=False, split=False):
    TABN[0] += 1
    cs = ("cellbs", "cells") if small else ("cellb", "cell")
    data = [[Paragraph(fx(str(c)), st[cs[0] if i == 0 else cs[1]]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad)]))
    out = []
    if cap: out.append(P(f"<b>Table {TABN[0]}.</b> {cap}", "cap"))
    if split:  # long table: may break across pages; the caption stays with the first rows
        out.insert(0, CondPageBreak(1.2 * inch))
        out.append(t); out.append(Spacer(1, 8))
        return out
    out.append(t); out.append(Spacer(1, 8))
    return KeepTogether(out)

S = []
# ============================================================ front matter
S += [P("Critical Infeasibility:<br/>n-Lemmas, Higher-Order Obstructions<br/>and the One-State Trilemma", "title"),
      P("Sam Leizerman<br/>LIOR Research Initiative<br/>samleizerman@outlook.com · ORCID 0009-0000-0133-2291", "auth"),
      P("Draft, December 12, 2026. Machine-checked statements are cited by their Lean 4 declaration names (Appendix A).", "auth")]
S.append(P("<b>Abstract.</b> Let X be a set of alternatives, K a set of n ≥ 2 desiderata and σ : X → 2<super>K</super> "
           "a satisfaction map. We call (X, K, σ) an <i>n-lemma</i> when no alternative satisfies all of K but every "
           "(n−1)-element subset of K is satisfied by some alternative; equivalently, the family of achievable sets is the "
           "boundary ∂Δ<sub>K</sub> of the simplex on K, a hollow simplex. We prove the elementary theory: characterisations, "
           "deficits, the effect of adding alternatives, and tensor products, under which an n-lemma and an n′-lemma never "
           "form an (n+n′)-lemma. Reading the desiderata as agents, an n-lemma is a genuinely n-body obstruction: it agrees "
           "with a fully satisfiable situation on every group of fewer than n agents, so for n ≥ 3 its achievable family is "
           "not the clique complex of any graph. It can nevertheless arise from pairwise constraints: a ring of agents, each "
           "constraining only its relation to the next, is an n-lemma exactly when the ring is frustrated in the spin-glass "
           "sense. When outcomes form a finite-dimensional real vector space E and each agent accepts a convex set, Helly's theorem gives "
           "n ≤ dim E + 1, attained whenever dim E ≥ 1; without convexity no bound holds, even on a line. Our running instance "
           "is a political trilemma with three alternatives, whose factual premises we take as given; two symmetric games "
           "whose efficient and maximin strategies differ supply dilemmas of a second kind. For the trilemma we compare five "
           "kinds of structure on the Boolean cube {0,1}<super>3</super> of satisfaction vectors. (i) Its symmetry group within the hyperoctahedral group B<sub>3</sub> "
           "is S<sub>3</sub>; SO(3) and SU(3) act only after an encoding that the data do not supply, and on closures "
           "ΨΨ† SU(3) acts, but only its monomial elements induce maps on the diagonal (Born) weights, and these maps form the Weyl group S<sub>3</sub>. (ii) Under all "
           "invertible congruences the number of unsatisfied desiderata is the positive index of inertia of the closure; for dilemmas the positive semidefinite "
           "2×2 Hermitian matrices form the closed future light cone, whose trace-one slice is the Bloch ball. (iii) Partial satisfaction admits "
           "inequivalent readings with different maximal elements. (iv) Irreversible moves generate transformation monoids "
           "whose group of units is S<sub>3</sub>, and the categories of reachable states separate the one-state from the "
           "two-state system only through whether one move must precede the others. (v) On the exterior algebra Λ(ℝ<super>K</super>) the invertible "
           "bit flips are sums of two nilpotent, one-way operators. The definitions and results tagged [Lean] (listed in Appendix A) are formalised in Lean 4 "
           "with Mathlib (Proposition 3.13(b) also uses Physlib); the remainder are proved in the text or computed, and each statement is labelled accordingly.", "abs"))
S.append(P("<b>Verification tools.</b> Lean 4 v4.35.0 with Mathlib v4.35.0 and Physlib (rev 8c87bdf); SymPy 1.14.0; "
           "mypy 2.3.1; Pyright 1.1.414; beartype 0.23.1; jaxtyping 0.3.11; Z3 5.5.0.0; Hypothesis 6.173.2; "
           "python-flint (Arb) 0.9.0; SageMath 10.10; Cadabra 2.6.1; Pint 0.26.2; CrossHair 0.0.118; mutmut 3.10.0.", "abs"))

# ============================================================ table of contents
S.append(CondPageBreak(3.4 * inch))
S.append(P("Contents", "h2"))
TOC = TableOfContents(dotsMinLevel=0)
TOC.levelStyles = [ParagraphStyle("toc1", fontName="SeB", fontSize=9.4, leading=12.5, leftIndent=0, firstLineIndent=0, textColor=INK),
                   ParagraphStyle("toc2", fontName="Se", fontSize=8.9, leading=11.6, leftIndent=18, firstLineIndent=0, textColor=INK)]
S.append(TOC)

# ============================================================ 1 Introduction
S.append(P("1  Introduction", "h1"))
S.append(P("A <i>dilemma</i> is usually described informally as a choice between two options, each failing something "
           "we want. A <i>trilemma</i> is the three-way version: any two of three desiderata can be had together, "
           "but not all three. These words are used in economics (the 'impossible trinity'), in distributed systems "
           "(the CAP theorem) and in political argument, but they are rarely given a definition precise enough to "
           "prove anything about. This paper supplies one, and then asks what further mathematical structure a "
           "concrete trilemma does and does not carry."))
S.append(P("Our running example is a political poster, the <i>One-State Trilemma</i>. It lists three desiderata for "
           "a single state between the Jordan River and the Mediterranean: S, Jewish self-determination and "
           "security; D, democracy; H, no crimes against humanity. It lists three one-state alternatives, each "
           "satisfying exactly two of them, and offers a two-state arrangement that is claimed to satisfy all three. "
           "Whether those premises are true is an empirical and political question that this paper does not "
           "address: we take the poster's table as data and study its form. Two further posters, on game-theoretic "
           "'conformity' and a three-level 'weakest-link' game, give instances of a different kind, in which the "
           "desiderata are solution concepts of a game."))
S.append(P("Contributions.", "h2"))
S += li([
    "Definition 2.2 of an n-lemma, in which n is a parameter, together with Lemma 2.5 (three equivalent forms), "
    "Corollary 2.6 (deficits), Proposition 2.8 (adding a fully satisfying alternative destroys the n-lemma) and "
    "Proposition 2.10 (the tensor product of a triple whose desiderata set is nonempty with a critically infeasible triple, such as an n-lemma, is not critically "
    "infeasible; in particular an n-lemma ⊗ n′-lemma is never an (n+n′)-lemma).",
    "Section 2.1, n agents: an n-lemma agrees with a fully satisfiable situation on every group of fewer than n "
    "agents (Proposition 2.12), so for n ≥ 3 its achievable family is not the clique complex of any graph; a ring of n agents, "
    "each constraining only its relation to the next, is an n-lemma iff its twists have odd sum, which is a frustrated "
    "plaquette (Proposition 2.13); and when outcomes form a finite-dimensional real vector space E and each agent accepts a convex set, "
    "Helly's theorem gives n ≤ dim E + 1, with equality attained for every dim E ≥ 1 (Theorem 2.16).",
    "Definition 2.3 of a strategic dilemma for finite symmetric two-player games, and the classification of the "
    "conformity game and the two-player weakest-link game as 2-lemmas (Proposition 8.3). The weakest-link game has three "
    "strategies but is not a trilemma.",
    "For the poster's trilemma encoded on {0,1}<super>3</super>: its symmetry group within the hyperoctahedral group "
    "is S<sub>3</sub> (Proposition 3.3), and continuous encodings via SO(3) or SU(3) require an extra moment-map "
    "step under which neither group acts on the target compatibly with the encoding (Proposition 3.5). Lifted to a carrier closure ΨΨ†, SU(3) acts, "
    "but only its monomial elements induce maps on the observable Born weights, and these maps form the Weyl group S<sub>3</sub> (Proposition 3.8). Under all invertible congruences, Sylvester's law of inertia makes the deficit number the positive index of inertia of the closure (Proposition 3.12); for dilemmas the positive semidefinite 2×2 Hermitian matrices form the closed future light cone, with the rows null and boosts acting on Born weights as shifts of log-odds (Proposition 3.13); the trace-one slice is the Bloch ball, with the two rows at its poles and the resolved two-state closure, the apex G = 0 of the cone, has no state (Proposition 3.14).",
    "Three readings of partial satisfaction, with their maximal elements and max-min values (Proposition 4.2), and "
    "the fact that the only stochastic matrices with stochastic inverse are permutations (Lemma 4.4).",
    "Transformation monoids of irreversible moves with unit group S<sub>3</sub> (Theorem 5.4), an exact formula for "
    "the advantage of performing a precondition first (Proposition 5.9), and categories of reachable states in which the "
    "one-state system includes into the two-state system as an equivalence or only as a reflection, according "
    "to whether the precondition is enforced (Theorem 6.3), while no generator-preserving functor relates the action categories (Proposition 6.5).",
    "The identity ê<sub>i</sub> = c<sub>i</sub><super>†</super> + c<sub>i</sub> on Λ(ℝ<super>K</super>), which writes each "
    "invertible bit flip as the sum of two nilpotent one-way operators (Proposition 7.2).",
])
S.append(P("Structure of the paper.", "h2"))
S.append(P("Section 2 defines n-lemmas and proves their basic properties; Section 2.1 reads the desiderata as agents. Section 3 fixes the cube encoding of the "
           "trilemma and determines its symmetries. Section 4 treats partial satisfaction. Section 5 introduces moves, "
           "transformation monoids and continuous flows; Section 6 the corresponding categories. Section 7 relates the "
           "cube to exterior and Clifford algebras. Section 8 treats the two games. Section 9 concludes and lists open "
           "questions. Appendix A describes the formalisation and computations; Appendix B is an informal summary that makes no claims beyond those in the body. Appendix C is an exploratory walkabout through quark colour, with its own labelled statements, on which nothing in the body depends. Appendix Oy is a semi-satirical walkabout through deliberation that generates its own objections."))
S.append(P("A reader's guide.", "h2"))
S.append(P("The basic datum (X, K, ⊨<sub>σ</sub>) of Definition 2.1 is nothing more than a relation between alternatives and "
           "desiderata. Readers from categorical logic may recognise it as a formal context in the sense of formal concept "
           "analysis [1] or as an object of the Chu construction over the two-element set [2]; a set J of desiderata is "
           "achievable exactly when its extent, the set of alternatives satisfying every member of J, is nonempty. "
           "Definition 2.2 asks only about the shape of the achievable family, which is a simplicial complex on K: an "
           "n-lemma is the case in which that complex is the boundary of a simplex, a sphere of dimension n − 2. "
           "Section 2 is the main part of the paper about general n; elsewhere, Propositions 3.13 and 3.14 concern dilemmas and "
           "Proposition 7.2(a) holds for every finite K. Otherwise, from Section 3 on we fix the poster's trilemma and ask, "
           "one structure at a time, whether the data force that structure or whether it has to be added: symmetry "
           "groups (Section 3), degrees of satisfaction (Section 4), one-way moves and their monoids and categories "
           "(Sections 5 and 6), and the algebra carried by the cube of deficit sets (Section 7). After Section 2 and "
           "Definition 3.1, the blocks Section 3, Section 4, Sections 5–6 and Section 7 can be read in any order, apart from "
           "explicit cross-references. Section 8 is a second family of examples, in which the desiderata are solution "
           "concepts of a game rather than political goals."))
S.append(P("Status of statements.", "h2"))
S.append(P(f"Each result carries a bracketed tag or is proved in the text. [Lean: {M('name')}] means the statement, as written, is a "
           "type-checked Lean 4 theorem using only the axioms propext, Classical.choice and Quot.sound. "
           f"[Computation: {M('file')}] means exhaustive enumeration or exact symbolic computation in the named script. [numerical: file] (also written 'numerical:' inside a tag) marks sampling or floating-point evidence, not proof. A Lean tag with a qualifier (e.g. 'Lean (the form)', 'Lean (a–c)', 'non-positivity only') formalises exactly the part named. "
           "Untagged results are proved in the text. Shaded boxes headed <i>In plain words</i> are informal explainers for readers "
           "from other fields; like Remarks, they make no claims. Remarks contain interpretation and make no mathematical claim "
           "beyond what they cite. Lean indices are 0-based; the text uses names S, D, H or indices 1, 2, 3."))

# ============================================================ 2 n-lemmas
S.append(P("2  n-Lemmas", "h1"))
S.append(P("This section isolates what dilemmas, trilemmas and their relatives have in common, shows that it is the "
           "same as a simple shape of the achievable family (Lemma 2.5), and records how that shape behaves under the "
           "obvious operations: adding an alternative (Proposition 2.8) and putting two problems side by side "
           "(Proposition 2.10). Section 2.1 then asks what an n-lemma looks like when each desideratum belongs to a "
           "different agent."))
S.append(P("Throughout, 2<super>K</super> is the power set of K, ordered by inclusion."))
S.append(env("Definition", "2.1", "Let X and K be finite sets and σ : X → 2<super>K</super>. (Equivalently, a relation "
             "⊨<sub>σ</sub> ⊆ X × K with x ⊨<sub>σ</sub> i iff i ∈ σ(x).) We call X the <i>alternatives</i>, K the "
             "<i>desiderata</i> and σ the <i>satisfaction map</i>. A set J ⊆ K is <i>σ-achievable</i> if J ⊆ σ(x) for "
             "some x ∈ X. The <i>achievable family</i> is F<sub>σ</sub> = {J ⊆ K : J is σ-achievable}, the down-set of "
             "σ(X) in 2<super>K</super>. If X = ∅ then F<sub>σ</sub> = ∅.", "achievable", f"Lean: {M('Achievable')}; K is {M('D')} in Lean"))
S.append(env("Definition", "2.2", "Let n ≥ 2. The triple (X, K, σ) is an <i>n-lemma</i> if (i) |K| = n; (ii) K ∉ "
             "F<sub>σ</sub>; (iii) K ∖ {i} ∈ F<sub>σ</sub> for every i ∈ K. Conditions (ii) and (iii) together are "
             "called <i>critical infeasibility</i>. A <i>dilemma</i> is a 2-lemma and a <i>trilemma</i> is a 3-lemma.",
             "n-lemma", f"Lean: {M('IsNLemmaOf n σ')} := 2 ≤ n ∧ card D = n ∧ {M('IsNLemma σ')}"))
S.append(eli('what an n-lemma is', "You want n things at once. Every way of giving up exactly one of them is available, but nothing gives you all n. Economists know a 3-lemma as the <i>impossible trinity</i>: a country cannot have a fixed exchange rate, free capital movement and an independent interest-rate policy all at once, but any two are possible. Engineers know the 'fast, cheap, good: pick two' triangle, and distributed-systems people cite the CAP theorem in the same shape. Definition 2.2 is the common skeleton of all of these; whether a particular real-world list really has this shape is a factual question outside the mathematics."))
S.append(P("The problem the data pose is: <i>decide whether K ∈ F<sub>σ</sub></i>, that is, whether some single "
           "alternative satisfies every desideratum. An n-lemma is the case in which the answer is no, but only "
           "barely: every way of dropping one desideratum makes the answer yes. For n = 1 condition (iii) would "
           "say only that X ≠ ∅, and for n = 0 condition (ii) would force X = ∅; these degenerate cases are excluded."))
S.append(env("Definition", "2.3", "A <i>finite symmetric two-player game</i> is a finite nonempty set A of strategies "
             "with a payoff function u : A × A → ℤ; the row player playing a against b receives u(a, b), the column "
             "player receives u(b, a). Put K = {eff, safe} and define σ<sub>u</sub> : A → 2<super>K</super> by: "
             "eff ∈ σ<sub>u</sub>(a) iff u(c, a) ≤ u(a, a) for all c ∈ A (so (a, a) is a symmetric pure-strategy Nash equilibrium) and "
             "u(a, a) ≥ u(b, b) for every b with the same property; safe ∈ σ<sub>u</sub>(a) iff "
             "min<sub>b</sub> u(a, b) ≥ min<sub>b</sub> u(c, b) for all c ∈ A (a is a pure maximin strategy). "
             "The game is a <i>strategic dilemma</i> if (A, K, σ<sub>u</sub>) is a 2-lemma.", "strategic dilemma",
             f"Lean: {M('σGame')}; {M('Safe')} is stated in ∀∃∀ form, equivalent since A is finite and nonempty"))

S.append(env("Example", "2.4", "(The poster.) K = {S, D, H} and X = {minority rule, non-democracy, expulsion} with "
             "σ(minority rule) = {D, H}, σ(non-democracy) = {S, H}, σ(expulsion) = {S, D}. This is a 3-lemma. "
             "Adjoining a fourth alternative, two states, with σ(two states) = K, gives data that are not an n-lemma.",
             tag=f"Lean: {M('poster_trilemma')}, {M('two_state_resolves')} (n = 3), {M('resolved_of_top')} (every n)"))

S.append(env("Lemma", "2.5", "For finite X, K with |K| ≥ 1 the following are equivalent: "
             "(a) critical infeasibility; (b) F<sub>σ</sub> = 2<super>K</super> ∖ {K}, i.e. F<sub>σ</sub>, viewed as an abstract "
             "simplicial complex on vertex set K, is the boundary ∂Δ<sub>K</sub> of the full simplex; (c) σ(x) ≠ K for "
             "every x, and every coatom K ∖ {i} equals σ(x) for some x. In particular, under (a) the ⊆-maximal "
             "elements of σ(X) are exactly the |K| coatoms K ∖ {i}, i ∈ K.",
             tag=f"Lean: {M('isNLemma_iff_family')}, {M('isNLemma_iff_coatoms')}, {M('under_coatom')}, {M('coatom_attained')}"))
S.append(proof("(a)⇒(b): K ∉ F<sub>σ</sub> by (ii). If J ≠ K pick i ∉ J; then J ⊆ K ∖ {i} ∈ F<sub>σ</sub>, and "
               "F<sub>σ</sub> is down-closed. (b)⇒(a) is immediate. (a)⇒(c): by (iii), K ∖ {i} ⊆ σ(x) for some x, "
               "and σ(x) ≠ K by (ii), so σ(x) = K ∖ {i}. (c)⇒(a): K ⊆ σ(x) would give σ(x) = K, so (ii) holds; "
               "K ∖ {i} = σ(x) ∈ F<sub>σ</sub>, so (iii) holds. For maximality: every σ(x) is a proper subset of K, "
               "hence lies under some coatom, and every coatom is attained."))
S.append(eli('the hollow triangle', "Draw the n desiderata as the corners of a simplex: a triangle when n = 3, a tetrahedron when n = 4. A set of desiderata you can achieve together is a face. In an n-lemma every face is there except the very largest one, so the shape is hollow: a triangle's outline without its inside, or a tetrahedron's skin without its solid. The two-state row of the poster is exactly the piece that fills the triangle in."))
S.append(P("Lemma 2.5(c) counts satisfaction <i>sets</i>, not alternatives: several alternatives may share the same "
           "σ(x). What the data do not contain is any way to rank the n maximal sets K ∖ {i} against each other; "
           "that requires a weighting or priority rule outside (X, K, σ)."))
S.append(P("Topologically, for an n-lemma F<sub>σ</sub> = ∂Δ<sub>K</sub> (Lemma 2.5, (a) ⇒ (b)), the boundary of the (n − 1)-simplex, which is a "
           "triangulated (n − 2)-sphere. For n ≥ 3 its only nonzero reduced Betti number is "
           "β̃<sub>n−2</sub> = 1, so by the discrete Hodge theorem [3] the kernel of the Hodge Laplacian of F<sub>σ</sub> in degree n − 2 "
           "is isomorphic to its real homology there and is one-dimensional; for a trilemma it is spanned by the circulation around the hollow triangle. "
           "A fully satisfying alternative fills the simplex, which is contractible, and for n ≥ 3 the kernel in degree n − 2 becomes 0. "
           "(For n = 2, F<sub>σ</sub> is two points; the same statements hold in reduced homology, where the unreduced degree-0 kernel "
           "drops from dimension 2 to 1.) In the higher-order network literature, a hollow simplex models "
           "an interaction present on every proper subset of a group but absent for the whole group, and Hodge Laplacians are used to "
           "detect such structure [4], [5]; see "
           "[6] for simplicial and other higher-order structures in machine learning. "
           f"<font color='#555555'>[Lean, n = 3 over ℚ: {M('ker_L1hollow')}, {M('finrank_ker_L1hollow')}, {M('ker_L1full')}; Computation: {M('hodge_check.py')} (exact, 2 ≤ n ≤ 6); the general case rests on the two facts cited]</font>"))
S.append(env("Corollary", "2.6", "In an n-lemma every alternative has a nonempty <i>deficit</i> K ∖ σ(x), and for "
             "each i ∈ K some alternative has deficit exactly {i}.",
             tag=f"Lean: {M('deficit_nonempty')}, {M('deficit_eq_singleton')}"))
S.append(env("Remark", "2.7", "Section 3 encodes σ(x) as a vector in {0,1}<super>K</super>; Corollary 2.6 then says "
             "that the vector v of every alternative has deficit number N(v) = |K| − Σ<sub>i</sub> v<sub>i</sub> ≥ 1, and that each of the |K| vectors with exactly one zero coordinate occurs."))
S.append(env("Proposition", "2.8", "If σ(x) = K for some x ∈ X, then (X, K, σ) is not an n-lemma for any n.",
             tag=f"Lean: {M('resolved_of_top')}"))
S.append(P("Proposition 2.8 is the negation of condition (ii), recorded because of its reading: an n-lemma cannot be "
           "removed by any choice inside X. Removing it requires changing the data, by enlarging X (as the two-state "
           "row does), changing σ, or changing K. Sections 5 and 6 study dynamic versions of this distinction."))
S.append(env("Definition", "2.9", "The <i>tensor product</i> of (X, K, σ) and (X′, K′, σ′) is "
             "(X × X′, K ⊔ K′, σ ⊗ σ′) with (σ ⊗ σ′)(x, x′) = σ(x) ⊔ σ′(x′).", tag=f"Lean: {M('tensor')}"))
S.append(env("Proposition", "2.10", "(a) J ⊔ J′ is (σ ⊗ σ′)-achievable iff J is σ-achievable and J′ is "
             "σ′-achievable; so F<sub>σ⊗σ′</sub> is the join F<sub>σ</sub> ∗ F<sub>σ′</sub> of simplicial complexes. "
             "(b) If K ≠ ∅ and (X′, K′, σ′) is critically infeasible, then the tensor product is not critically "
             "infeasible. In particular the tensor product of an n-lemma and an n′-lemma is never an (n+n′)-lemma.",
             tag=f"Lean: {M('tensor_achievable')}, {M('tensor_not_nlemma')}"))
S.append(proof("(a) Inclusion in a disjoint union is componentwise. (b) Pick i ∈ K. Condition (iii) for the tensor "
               "product would give (x, x′) with (K ⊔ K′) ∖ {i} ⊆ σ(x) ⊔ σ′(x′); then K′ ⊆ σ′(x′), contradicting (ii) "
               "for σ′."))
S.append(eli('putting problems side by side', "Proposition 2.10 says that two separate impossibilities do not merge into one bigger impossibility of the same kind. A government facing the impossible trinity in monetary policy and, separately, a 'pick two' choice in healthcare does not face one 6-lemma: dropping one monetary goal still leaves the healthcare problem unsolved. In topology this is the join of two hollow simplices, which is no longer hollow in the right way."))
S.append(env("Proposition", "2.11", "Let a, b be two strategies of a symmetric game, write u<sub>aa</sub> = u(a, a), u<sub>ab</sub> = u(a, b), "
             "u<sub>ba</sub> = u(b, a), u<sub>bb</sub> = u(b, b), and suppose d = (u<sub>aa</sub> − u<sub>ba</sub>) + (u<sub>bb</sub> − u<sub>ab</sub>) &gt; 0. If the partner "
             "plays a with probability q ∈ ℚ and b otherwise, then a has strictly higher expected payoff than b iff "
             "q &gt; (u<sub>bb</sub> − u<sub>ab</sub>)/d.", tag=f"Lean: {M('threshold')}"))

# ============================================================ 3 cube
S.append(eli('games as dilemmas', "In many two-player games one strategy gives the best outcome if everyone cooperates, and another protects you if they do not. Rousseau's stag hunt is the classic case: hunting the stag together feeds everyone, while hunting hare alone is safe but meagre. Definition 2.3 makes 'best' and 'safe' two desiderata, and a dilemma means no single strategy is both. Proposition 2.11 is the tipping point familiar from epidemiology and marketing: cooperating pays once you believe enough others will cooperate too."))
S.append(P("2.1  Agents and higher-order interactions", "h2"))
S.append(P("Suppose each desideratum belongs to a different agent: K is a set of n agents, X a set of joint outcomes, and "
           "i ∈ σ(x) means that agent i accepts the outcome x. An n-lemma is then a situation in which any n − 1 of the "
           "agents can be satisfied together but all n cannot. Two questions are natural. The first comes from the study of "
           "higher-order interactions in networks [4], [5], [7], [8]: is the obstruction a genuine n-agent effect, or is it "
           "assembled from smaller ones? The second is geometric: if outcomes can be mixed and every agent accepts a convex "
           "set of outcomes, how many agents can an n-lemma involve? Propositions 2.12 and 2.13 answer the first question "
           "and Theorem 2.16 the second."))
S.append(env("Proposition", "2.12", "Let (X, K, σ) be an n-lemma and (X′, K, σ′) any data with K ∈ F<sub>σ′</sub>. Then for "
             "every J ≠ K, J ∈ F<sub>σ</sub> iff J ∈ F<sub>σ′</sub>. In particular every set of fewer than n agents is "
             "achievable in an n-lemma. (b) For n ≥ 3, F<sub>σ</sub> is not the clique complex of any graph.",
             tag=f"Lean (a): {M('lower_order_blind')}, {M('achievable_of_ne_univ')}, {M('achievable_of_card_lt')}"))
S.append(proof("If J ≠ K then J ∈ F<sub>σ</sub> by Lemma 2.5(b), and J ⊆ K ∈ F<sub>σ′</sub>, so J ∈ F<sub>σ′</sub>. (b) If F<sub>σ</sub> were the clique complex of a graph Θ, then Θ would be the 1-skeleton of F<sub>σ</sub>, which for n ≥ 3 is the complete graph on K, since every singleton and every pair lies in F<sub>σ</sub>; its clique complex is Δ<sub>K</sub> ∋ K ∉ F<sub>σ</sub>."))
S.append(P("So no statistic that looks only at groups of fewer than n agents can tell an n-lemma from a situation in "
           "which everyone can be satisfied: the pairwise compatibility graph, the list of achievable triples, and so on "
           "up to order n − 1, all coincide. By Proposition 2.12(b), for n ≥ 3 F<sub>σ</sub> is not the clique complex of any graph (for n = 2 it is that of the edgeless graph). A model that "
           "records pairwise interactions and fills in every clique cannot represent an n-lemma. This is the gap between "
           "a graph and a hypergraph or simplicial complex that the higher-order network literature addresses [7], "
           "[8]; in its language an n-lemma is a hollow (n − 1)-simplex, a group interaction missing from a group all "
           "of whose proper subgroups interact."))
S.append(env("Proposition", "2.13", "(Frustrated ring.) Let n ≥ 2 and index the agents by ℤ/n. Let X = "
             "(ℤ/2)<super>ℤ/n</super>, so that each agent i chooses a bit x<sub>i</sub>; fix twists υ ∈ "
             "(ℤ/2)<super>ℤ/n</super>, and let i ∈ σ(x) iff x<sub>i+1</sub> = x<sub>i</sub> + υ<sub>i</sub>. Thus agent i "
             "wants to match its successor if υ<sub>i</sub> = 0 and to differ from it if υ<sub>i</sub> = 1. Then K ∈ "
             "F<sub>σ</sub> iff Σ<sub>i</sub> υ<sub>i</sub> = 0, and (X, K, σ) is an n-lemma iff Σ<sub>i</sub> "
             "υ<sub>i</sub> = 1.",
             tag=f"Lean: {M('ring_achievable_univ_iff')}, {M('ring_isNLemma_iff')}, {M('ring_isNLemmaOf')}; Computation: {M('agents_check.py')} (n ≤ 7, all υ)"))
S.append(proof("If x satisfies every agent, summing x<sub>i+1</sub> = x<sub>i</sub> + υ<sub>i</sub> over i gives "
               "Σ x<sub>i</sub> = Σ x<sub>i</sub> + Σ υ<sub>i</sub>, so Σ υ<sub>i</sub> = 0. Conversely, if Σ υ<sub>i</sub> = 0, "
               "label the agents 0, …, n − 1; the partial sums x<sub>k</sub> = Σ<sub>0≤i&lt;k</sub> υ<sub>i</sub> satisfy "
               "agents 0, …, n − 2 by construction, and agent n − 1 because x<sub>0</sub> = 0 = x<sub>n−1</sub> + "
               "υ<sub>n−1</sub>. If Σ υ<sub>i</sub> = 1, replacing υ<sub>j</sub> by υ<sub>j</sub> + 1 gives twists with sum 0; "
               "an outcome that satisfies every agent for the new twists satisfies every agent other than j for the old ones. "
               "So K ∉ F<sub>σ</sub> and K ∖ {j} ∈ F<sub>σ</sub> for every j. Conversely, an n-lemma has K ∉ F<sub>σ</sub>, so Σ υ<sub>i</sub> ≠ 0 by the first part, i.e. Σ υ<sub>i</sub> = 1."))
S.append(P("Every constraint in Proposition 2.13 involves two agents, yet by Proposition 2.12 the obstruction is invisible "
           "to every group of n − 1 of them. In physical language, write each bit as a sign (−1)<super>x<sub>i</sub></super> ∈ "
           "{±1}: agent i is satisfied iff (−1)<super>x<sub>i</sub></super>(−1)<super>x<sub>i+1</sub></super> = (−1)<super>υ<sub>i</sub></super>, and "
           "Σ υ<sub>i</sub> = 1 says that the product of the couplings around the ring is −1. This is a frustrated plaquette "
           "in the sense of spin-glass theory [9]: a ring of Ising bonds that no spin configuration satisfies, although "
           "any n − 1 of the bonds can be satisfied together. The case υ<sub>i</sub> = 1 for all i, in which every agent wants "
           "to differ from its successor, is two-colouring the n-cycle, and is an n-lemma exactly when n is odd. Higher-order "
           "obstructions can therefore arise from purely pairwise couplings; see [8] for the general distinction between "
           "higher-order structure and higher-order dynamics."))
S.append(env("Remark", "2.14", "Let each agent choose a real number x<sub>i</sub> instead of a bit, so X = ℝ<super>ℤ/n</super>, and read "
             "the same constraint as x<sub>i+1</sub> = (−1)<super>υ<sub>i</sub></super>x<sub>i</sub>. Every acceptance "
             "set is then a linear subspace, and x = 0 satisfies all agents. In sign form, the frustration of Proposition 2.13 "
             "lives in the restriction to x<sub>i</sub> = ±1, which is not convex. Theorem 2.16 below says how far convexity alone "
             "limits n-lemmas."))
S.append(env("Lemma", "2.15", "For i ∈ K let Acc<sub>i</sub> = {x ∈ X : i ∈ σ(x)}, the set of outcomes agent i accepts. "
             "Then J ∈ F<sub>σ</sub> iff ⋂<sub>i∈J</sub> Acc<sub>i</sub> ≠ ∅, the empty intersection being X. So "
             "F<sub>σ</sub> is the nerve of the family (Acc<sub>i</sub>)<sub>i∈K</sub>, and by Lemma 2.5 (X, K, σ) is an "
             "n-lemma iff any n − 1 of the acceptance sets have a common point but all n do not.",
             tag=f"Lean: {M('achievable_iff_nerve')}"))
S.append(P("Definitions 2.1 and 2.2, the implication (a) ⇒ (b) of Lemma 2.5, Proposition 2.12 and Lemma 2.15 never use "
           "that X is finite, and their Lean forms do not assume it; for Theorem 2.16 we drop that assumption."))
S.append(env("Theorem", "2.16", "(Helly's bound.) Let E be a finite-dimensional real vector space, take X = E, and suppose "
             "every Acc<sub>i</sub> is convex. (a) If (E, K, σ) is an n-lemma, then n ≤ dim E + 1. (b) The bound is "
             "attained: for n ≥ 2, the n convex sets Acc<sub>i</sub> = {x ∈ ℝ<super>n−1</super> : x<sub>i</sub> ≥ 1} "
             "(1 ≤ i ≤ n − 1) and Acc<sub>n</sub> = {x : x<sub>1</sub> + ⋯ + x<sub>n−1</sub> ≤ n − 2} form an n-lemma in "
             "E = ℝ<super>n−1</super>.",
             tag=f"Lean: {M('helly_nlemma_bound')} (from Mathlib's {M('Convex.helly_theorem′')}); {M('halfσ_isNLemmaOf')}, "
                 f"{M('halfσ_convex')}, {M('finrank_halfspace')} (Lean's dimension parameter is n − 1); numerical: {M('agents_check.py')} (exact arithmetic on random half-line and half-plane families; evidence only)"))
S.append(proof("(a) Helly's theorem [10] states that if finitely many convex subsets of E are such that every subfamily of at most dim E + 1 "
               "of them has a common point, then all of them do. Suppose n ≥ dim E + 2. Every subfamily of at most dim E + 1 "
               "acceptance sets omits some agent, so it has a common point by Proposition 2.12 and Lemma 2.15. By Helly's "
               "theorem all n acceptance sets meet, so K ∈ F<sub>σ</sub>, contradicting (ii). (b) The point (1, …, 1) "
               "satisfies agents 1, …, n − 1; the point with x<sub>j</sub> = 0 and all other coordinates 1 satisfies every "
               "agent except j; and a point satisfying all n agents would have x<sub>1</sub> + ⋯ + x<sub>n−1</sub> ≥ n − 1 "
               "&gt; n − 2."))
S.append(P("Theorem 2.16 is a statement about compromise. If outcomes can be mixed, and an agent who accepts two outcomes "
           "accepts every mixture of them, then an n-agent n-lemma needs at least n − 1 independent directions in which to "
           "compromise. On a single left–right axis, where acceptance sets are intervals, the only n-lemmas are dilemmas: "
           "three intervals that meet pairwise have a common point. Equivalently (the contrapositive), an n-lemma among n agents "
           "whose outcomes form a space of dimension at most n − 2 must involve an acceptance set that is not convex. "
           "Convexity is essential here: without it there is no bound even on a line (Example 2.17). Two analogies, not "
           "consequences of Theorem 2.16: in Remark 2.14 the convex relaxation of the ring is resolved by a common point, and "
           "in Section 4 the reading of partial satisfaction that preserves the poster's slogan is the one whose feasible set "
           "is not convex (Proposition 4.2(c))."))
S.append(env("Example", "2.17", "(No bound without convexity.) Let n ≥ 2, E = ℝ, Acc<sub>1</sub> = [1.6, ∞), "
             "Acc<sub>k</sub> = (−∞, k − 0.6] ∪ [k + 0.6, ∞) for 1 &lt; k &lt; n, and Acc<sub>n</sub> = (−∞, n − 0.6]. Then "
             "(ℝ, K, σ) is an n-lemma, each Acc<sub>i</sub> being a union of at most two intervals.",
             tag=f"Computation: {M('agents_check.py')}, n ≤ 8"))
S.append(proof("The complements (−∞, 1.6), (k − 0.6, k + 0.6) for 1 &lt; k &lt; n, and (n − 0.6, ∞) are open intervals, "
               "and consecutive ones overlap, so together they cover ℝ; hence the Acc<sub>i</sub> have no common point. The "
               "point j lies only in the j-th complement, so j ∈ Acc<sub>i</sub> for every i ≠ j."))
S.append(eli('many agents, one impossibility', "Three friends choosing a restaurant: any two of them can agree on somewhere, but all three cannot. Proposition 2.12 says you cannot detect this by asking pairs, because every pair is happy. Proposition 2.13 is a party puzzle: seat people round a table, each wanting to wear a different colour from the person on their right, with only two colours available. With an even number of people it works; with an odd number it fails, yet it works as soon as any one person stops caring. Physicists call this frustration. Helly's theorem adds the geometric side: if choices can be blended and everyone's acceptable blends form a region without dents, then a three-way deadlock needs at least two independent issues to disagree about; on a single left–right scale, if every two people can agree, all three can."))
S.append(P("3  The cube encoding and its symmetries", "h1"))
S.append(P("Sections 3 to 7 mainly study a single trilemma, the poster's (Propositions 3.13 and 3.14 on dilemmas and Proposition 7.2(a) "
           "for every finite K are the exceptions), and ask in turn which familiar mathematical "
           "structures it carries. The method is the same each time: state the structure, then check whether the "
           "poster's data force it or whether it has to be added by hand. This section begins with symmetry. Within the "
           "hyperoctahedral group of the cube, the symmetries that preserve the poster's rows are exactly the six "
           "relabellings of the desiderata (Proposition 3.3). Continuous groups enter only through an encoding that the data "
           "do not contain, and Sections 3.1 and 3.2 make precise where they enter and what of them survives on observable "
           "quantities."))
S.append(P("From here until Section 7, K = {S, D, H}, identified with {1, 2, 3} in that order."))
S.append(env("Definition", "3.1", "The <i>satisfaction vector</i> of x is v(x) ∈ {0,1}<super>3</super>, v<sub>i</sub> = 1 "
             "iff i ∈ σ(x). For v ∈ {0,1}<super>3</super> write δ(v) = (1,1,1) − v for the <i>deficit vector</i>, "
             "Z(v) = {i : v<sub>i</sub> = 0} for the <i>deficit set</i> and N(v) = |Z(v)| = 3 − (v<sub>1</sub>+v<sub>2</sub>+v<sub>3</sub>) "
             "for the <i>deficit number</i>. The poster's rows are ρ<sub>1</sub> = (0,1,1), ρ<sub>2</sub> = (1,0,1), "
             "ρ<sub>3</sub> = (1,1,0), with δ(ρ<sub>i</sub>) = e<sub>i</sub>; the two-state vertex is (1,1,1)."))
S.append(fig("f_cube", 3.9 * inch, "The cube {0,1}<super>3</super> graded by N: 1 + 3 + 3 + 1 vertices with N = 0, 1, 2, 3. "
             "The triangle is the set of points of [0,1]<super>3</super> with coordinate sum 2, spanned by the rows ρ<sub>i</sub>; the star is (1,1,1)."))
S.append(env("Definition", "3.2", "The hyperoctahedral group B<sub>3</sub> = (ℤ/2)<super>3</super> ⋊ S<sub>3</sub> acts on "
             "{0,1}<super>3</super> by (f, τ)·v = v∘τ<super>−1</super> + f (mod 2), with product (f, τ)(f′, τ′) = (f + f′∘τ<super>−1</super>, ττ′). These are exactly the 48 isometries "
             "of the Hamming cube. A <i>bit flip</i> is an element (f, id) with |f| = 1. For a subset or function on the "
             "cube, 'stabiliser' means setwise stabiliser, respectively the elements leaving the function invariant.", tag=f"Lean: {M('card_G3')}, {M('toSym_injective')}, {M('isIso_iff_mem_range')}, {M('card_isometries')}"))
S.append(env("Proposition", "3.3", "Let R = {ρ<sub>1</sub>, ρ<sub>2</sub>, ρ<sub>3</sub>}. Within B<sub>3</sub>, "
             "Stab(R) = Stab(N) = Stab({N ≥ 1}) = S<sub>3</sub> (the elements with f = 0). Exactly 18 elements of "
             "B<sub>3</sub> map some row to (1,1,1), and each has a flip part of weight 1. In the full symmetric group "
             "of the 8 vertices, Stab(R) has order 3!·5! = 720.", tag=f"Lean: {M('stab_R_iff')}, {M('stab_N_iff')}, {M('stab_NGE1_iff')}, {M('mem_stabSub_iff_stab')}, {M('stabSub_equiv_S3')}, {M('card_resolvers')}, {M('resolver_wt_one')}, {M('card_stabRPerm')}; Computation: {M('trilemma_exact.py')} (exhaustive), {M('trilemma_test.py')}"))
S.append(proof("Each element of B<sub>3</sub> sends exactly one vertex to (1,1,1), and each vertex is sent there by "
               "|Stab(1,1,1)| = 6 elements; three rows give 18. If (f, τ)·ρ<sub>i</sub> = ρ<sub>i</sub>∘τ<super>−1</super> + f = (1,1,1), then, since "
               "ρ<sub>i</sub>∘τ<super>−1</super> is again a row and differs from (1,1,1) in one coordinate, f has weight 1. Permutations preserve R, N and {N ≥ 1}. "
               "Conversely, (f, τ)·(1,1,1) = (1,1,1) + f, so preserving {N ≥ 1} (equivalently N, which vanishes only at (1,1,1)) forces f = 0; "
               "and the rows sum to 0 mod 2 while their images sum to f, so preserving R forces f = 0. Elements with f ≠ 0 change N on "
               "some vertex, and permutations preserve R and N."))
S.append(eli('symmetry', "A symmetry is a relabelling that leaves the problem looking the same. The three rows of the poster can be permuted in 6 ways, the same group as the symmetries of an equilateral triangle, and in chemistry the same group describes the ammonia molecule (point group C<sub>3v</sub>). The cube of all switch settings has 48 symmetries, but the other 42 either break up the poster's rows or change how many desiderata are missing. They are not relabellings of the same problem."))
S.append(fig("m_s3", W, "The six matrices of S<sub>3</sub> under the convention (P<sub>τ</sub>)<sub>τ(j), j</sub> = 1, "
             "acting on deficit vectors; they permute the rows ρ<sub>i</sub>."))
S.append(fig("m_flip", 4.2 * inch, "A bit flip sends ρ<sub>1</sub> to (1,1,1). It agrees with set<sub>1</sub> (Definition 5.2) on "
             "{v<sub>1</sub> = 0} and with clr<sub>1</sub> on {v<sub>1</sub> = 1}; it is an involution and changes N by ±1."))
S.append(env("Proposition", "3.4", "(Linearisation.) Let V = ℂ<super>{0,1}³</super> and send the basis vector of v to "
             "e<sub>Z(v)</sub> = e<sub>i₁</sub> ∧ … ∧ e<sub>i_N</sub> (i₁ &lt; … &lt; i<sub>N</sub>). This is a linear isomorphism "
             "V ≅ Λ<super>•</super>ℂ<super>3</super> taking the vertices with deficit number N onto Λ<super>N</super>ℂ<super>3</super>. "
             "As SU(3)-representations Λ<super>•</super>ℂ<super>3</super> ≅ <b>1</b> ⊕ <b>3</b> ⊕ <b>3</b>* ⊕ <b>1</b> "
             "(under U(3) the last two are <b>3</b>* ⊗ det and det). SU(3) acts on V, not on the eight vertices, and "
             "the isomorphism is not S<sub>3</sub>-equivariant: on Λ<super>3</super> a permutation τ acts by sgn τ, and on "
             "Λ<super>2</super> by a signed permutation of the e<sub>i</sub>∧e<sub>j</sub> (e.g. (123) sends e<sub>1</sub>∧e<sub>3</sub> to −e<sub>1</sub>∧e<sub>2</sub>). As S<sub>3</sub>-modules the layers N = 2 and N = 3 of V are triv ⊕ std and triv, while Λ<super>2</super>ℂ<super>3</super> ≅ std ⊕ sgn and Λ<super>3</super>ℂ<super>3</super> ≅ sgn, so no grade-preserving S<sub>3</sub>-equivariant isomorphism exists. Complementation v ↦ (1,1,1) − v corresponds to e<sub>Z</sub> ↦ ±e<sub>K∖Z</sub>, "
             "the Hodge star Λ<super>N</super> → Λ<super>3−N</super>."))
S.append(proof('Wedge products of increasing basis vectors form a basis of Λ<super>•</super>ℂ<super>3</super>, which gives the isomorphism and the grading, and Λ<super>N</super> of the fundamental gives the SU(3) decomposition. The transposition (12) fixes one of the three 2-subsets, so its trace on the N = 2 layer of V is 1, while on Λ<super>2</super>ℂ<super>3</super> it sends e<sub>1</sub>∧e<sub>2</sub> to −e<sub>1</sub>∧e<sub>2</sub> and swaps the other two, with trace −1; on Λ<super>3</super> it acts by −1 and on the N = 3 layer by 1. These characters give the stated decompositions. The Hodge star sends e<sub>Z</sub> to ±e<sub>K∖Z</sub>.'))
S.append(env("Proposition", "3.5", "Let μ(ψ) = (|ψ<sub>1</sub>|², |ψ<sub>2</sub>|², |ψ<sub>3</sub>|²). Then μ maps the unit "
             "spheres S² ⊂ ℝ³ and S⁵ ⊂ ℂ³ onto the simplex Δ² of nonnegative vectors in ℝ<super>3</super> with coordinate sum 1; "
             "μ(ψ) = μ(ψ′) iff each coordinate of ψ′ is the corresponding coordinate of ψ times a complex number of modulus 1 "
             "(times ±1 on S²). Δ² is the moment polytope of the "
             "maximal torus of diagonal matrices in SU(3) acting on ℂP² [11], after identifying the dual of the Lie algebra of the torus with the plane Σd<sub>i</sub> = 1 by an affine map, and subtraction from (1,1,1) identifies it with the triangle "
             "v<sub>1</sub>+v<sub>2</sub>+v<sub>3</sub> = 2. Neither SO(3) nor SU(3) acts on Δ² compatibly with μ. "
             "Under the linear encoding ψ ↦ ψ instead, the orbit SO(3)·e<sub>1</sub> meets Δ² only in "
             "{e<sub>1</sub>, e<sub>2</sub>, e<sub>3</sub>}.", tag=f"Lean: {M('mu_image_sphereC')}, {M('muR_image_sphereR')}, {M('mu_eq_iff')}, {M('muR_eq_iff')}, {M('muP_range')}, {M('muP_torus_invariant')}, {M('one_sub_bijOn_face')}, {M('no_equivariant_action_SO3')}, {M('no_equivariant_action_SU3')}, {M('SO3_orbit_e1_meets_simplex')}; the symplectic notion of moment polytope is from [11]; {M('linalg_check.py')}"))
S.append(proof("Surjectivity and the fibres of μ are immediate. (1,1,0)/√2 and (1,−1,0)/√2 have the same image under μ, "
               "but a rotation sends them to e<sub>1</sub> and e<sub>2</sub>, so no action on Δ² makes μ equivariant. "
               "For the linear statement: if ψ ∈ S² with ψ ≥ 0 and Σψ<sub>i</sub> = 1 = Σψ<sub>i</sub>², then "
               "Σψ<sub>i</sub>(1 − ψ<sub>i</sub>) = 0 forces ψ to be a basis vector."))
S.append(eli('amplitudes and probabilities', "In quantum mechanics a state has complex amplitudes, and the probabilities are their squared sizes (the Born rule). The map μ does exactly this: it turns a unit vector into three numbers that add to 1. Many different vectors give the same probabilities, so rotations of the vectors do not move the probabilities around consistently. That is why SU(3), the symmetry of quark colour, does not act on the trilemma's triangle unless something in the problem could measure the hidden phases."))
S.append(fig("f_encodings", W, "Left: under the linear encoding a random rotation does not preserve the coordinate sum. "
             "Middle and right: μ(SO(3)·e<sub>1</sub>) and μ(SU(3)·e<sub>1</sub>) both fill Δ², so μ-values alone do not "
             "distinguish the two groups (both are transitive on their spheres)."))
S.append(env("Proposition", "3.6", "One invariant that does separate real from complex states is the three-point Bargmann "
             "phase φ = arg(⟨ψ,ψ′⟩⟨ψ′,ψ″⟩⟨ψ″,ψ⟩) of three unit vectors for which this product is nonzero; it takes only the values 0 and π on real states (Figure 5). Using it "
             "would require comparing configurations coherently; nothing in the data supplies such an observable. "
             "Likewise SE(3) acts on ℝ³ ⊃ [0,1]³; if a translation vector is drawn uniformly from [−1,1]³, the translate of "
             "ρ<sub>1</sub> stays in the cube iff the vector's first coordinate lies in [0,1] and its other two in [−1,0], "
             "so exactly 7/8 of these translations move ρ<sub>1</sub> out of the cube."))
S.append(proof('For real vectors the product is real, so its argument is 0 or π when it is nonzero. The translate of ρ<sub>1</sub> = (0,1,1) by t lies in [0,1]<super>3</super> iff t<sub>1</sub> ∈ [0,1] and t<sub>2</sub>, t<sub>3</sub> ∈ [−1,0], a box of volume 1 inside [−1,1]<super>3</super>, of volume 8.'))
S.append(fig("f_phase", W, "Bargmann phase φ for triples of random real (left) and complex (right) unit vectors."))
S.append(P("3.1  The SU(3) carrier closure", "h2"))
S.append(P("Proposition 3.5 shows that SU(3) cannot act on the triangle of deficit weights directly, compatibly with μ. The natural place for "
           "it to act is one level up, on a <i>carrier</i> whose closure produces the weights, as in the Born rule: outcome i "
           "has probability tr(Π<sub>i</sub>ΨΨ†)/tr(ΨΨ†), where Π<sub>i</sub> = e<sub>i</sub>e<sub>i</sub><super>†</super> projects onto the i-th coordinate. For a type-theoretic account of quantum states, measurement and the "
           "Born rule, see Sati and Schreiber [12]."))
S.append(env("Definition", "3.7", "A <i>carrier</i> is a matrix Ψ ∈ ℂ<super>3×ℓ</super>, ℓ ≥ 1, with rows indexed by K = {S, D, H}. "
             "Its <i>closure</i> is G = ΨΨ† ∈ Herm(3), and for Ψ ≠ 0 its <i>state</i> is ω = G/tr G, with <i>Born weights</i> "
             "diag(ω) = (ω<sub>11</sub>, ω<sub>22</sub>, ω<sub>33</sub>) ∈ Δ². The group SU(3) acts on carriers by Ψ ↦ hΨ, hence on closures by "
             "G ↦ hGh†."))
S.append(env("Proposition", "3.8", "(a) G is positive semidefinite, rank G = rank Ψ, and G is unchanged by Ψ ↦ Ψh′ for h′ ∈ U(ℓ). "
             "(b) For ℓ = 1, Ψ = ψ ∈ ℂ<super>3</super> ∖ {0}: G<sub>ii</sub> = |ψ<sub>i</sub>|² and tr G = ‖ψ‖², so diag(ω) = μ(ψ/‖ψ‖); the Born "
             "weights of a rank-one closure are the moment map of Proposition 3.5. (c) The action of SU(3) preserves the spectrum "
             "of G (and so tr G, the total squared deficit) but not the Born weights; conjugation by a permutation matrix, a "
             "representative of the Weyl group S<sub>3</sub> of SU(3), permutes them. Moreover, h ∈ U(3) induces a map on Born weights (diag(hωh†) depends only on diag(ω) for all states ω) iff h is monomial; the induced maps are then the permutations of Δ², and the monomial elements of SU(3) form the normaliser of the diagonal torus, so the group acting on Born weights is the Weyl group S<sub>3</sub>. (d) The only SU(3)-fixed state is I/3, whose "
             "Born weights are the barycentre (⅓, ⅓, ⅓). (e) tr G = ‖Ψ‖<sub>F</sub>² (the Frobenius norm) vanishes iff Ψ = 0.",
             tag=f"Lean: {M('closure_props')}, {M('rank_one_diag')}, {M('rank_one_trace')}, {M('unitary_conj_charpoly')}, {M('SU3_moves_born_weights')}, "
                 f"{M('weyl_in_SU3_paper')}, {M('weyl_permutes_diag')}, {M('SU3_fixed_state_iff')}, {M('closure_trace')}; the monomial characterisation in (c): proof below; {M('su3_closure.py')}, {M('linalg_check.py')}"))
S.append(proof("(a) For ψ ∈ ℂ<super>3</super>, ψ†ΨΨ†ψ = ‖Ψ†ψ‖² ≥ 0; ker ΨΨ† = ker Ψ†; (Ψh′)(Ψh′)† = Ψh′h′†Ψ† = ΨΨ†. (b) is the diagonal and trace of ψψ†. "
               "(c) hGh† is similar to G; the permutation statement is the identity (P<sub>τ</sub>ωP<sub>τ</sub><super>†</super>)<sub>ii</sub> = "
               "ω<sub>τ<super>−1</super>(i)τ<super>−1</super>(i)</sub>, and a permutation matrix times a suitable scalar phase lies in SU(3). For the converse, (hωh†)<sub>ii</sub> = Σ<sub>j,k</sub> h<sub>ij</sub>h̄<sub>ik</sub>ω<sub>jk</sub>; for j ≠ k and small ε, I/3 + ε(E<sub>jk</sub> + E<sub>kj</sub>) and I/3 + εi(E<sub>jk</sub> − E<sub>kj</sub>) are states with Born weights (⅓, ⅓, ⅓), which forces 2Re and 2Im of h<sub>ij</sub>h̄<sub>ik</sub> to vanish, so each row of h has one nonzero entry; diagonal phases fix the weights. "
               "(d) A state fixed by SU(3) commutes with SU(3), which acts irreducibly on ℂ<super>3</super>, so by Schur's lemma it is "
               "scalar; tr ω = 1 gives I/3. (e) tr ΨΨ† = Σ|Ψ<sub>ij</sub>|²."))
S.append(env("Proposition", "3.9", "The qutrit state space is not a ball. Let λ<sub>1</sub>, …, λ<sub>8</sub> be the Gell-Mann matrices. The trace-one Hermitian "
             "matrices I/3 ± (1/√3)λ<sub>8</sub> lie at the same distance from I/3, but I/3 + (1/√3)λ<sub>8</sub> = diag(⅔, ⅔, −⅓) is not "
             "positive semidefinite, while I/3 − (1/√3)λ<sub>8</sub> = diag(0, 0, 1) is a pure state. "
             "In contrast, a 2×2 Hermitian matrix with coordinates (ζ<sub>0</sub>; ζ<sub>1</sub>, ζ<sub>2</sub>, ζ<sub>3</sub>) in the basis "
             "{identity, Pauli matrices} has determinant ζ<sub>0</sub>² − ζ<sub>1</sub>² − ζ<sub>2</sub>² − ζ<sub>3</sub>², a Minkowski quadratic form, "
             "and the states form the Bloch ball; on Herm(3) the determinant is a homogeneous cubic.",
             tag=f"Lean: {M('rhoPlus8_not_psd')} (non-positivity only), {M('SU3_fixed_state_iff')}; {M('su3_closure.py')} (sympy)"))
S.append(proof("Let Ξ be the set of states, a bounded convex subset of the trace-one hyperplane. A bounded set has at most one centre of symmetry: if the reflections in c and c′ both preserve Ξ, their composite is translation by 2(c′ − c), so c = c′. Conjugation by h ∈ SU(3) is an affine bijection of the hyperplane mapping Ξ onto Ξ, so if Ξ had a centre c then h·c would be a centre too, and h·c = c for all h. Also c ∈ Ξ, as the midpoint of x and its reflection. By Proposition 3.8(d), c = I/3. But the reflection of the state diag(0,0,1) in I/3 is diag(⅔,⅔,−⅓) ∉ Ξ. So Ξ is not centrally symmetric, hence not a ball for any norm."))
S.append(fig("m_gellmann", W, "The eight Gell-Mann matrices: six off-diagonal generators mix pairs of deficits, two diagonal "
             "generators change relative weights and phases."))
S.append(env("Remark", "3.10", "Proposition 3.8 locates the trilemma inside the SU(3) picture without assuming more than the "
             "data give. SU(3) acts on carriers and closures; on the Born weights, which are what the poster's table records, "
             "only the Weyl group S<sub>3</sub> acts (Proposition 3.8(c)), and that is the symmetry group of Proposition 3.3. The SU(3)-fixed "
             "state I/3 has Born weights (⅓, ⅓, ⅓), which subtraction from (1,1,1) (Proposition 3.5) sends to the barycentre (⅔, ⅔, ⅔), the symmetric compromise of reading <b>C</b> in Section 4. Since SU(3) preserves tr G, it moves "
             "the deficit around without reducing it; making the total deficit vanish requires Ψ → 0, which no group element does."))
S.append(eli("quantum version of the trilemma",
  "In quantum mechanics a source Ψ produces a state ΨΨ†, and the probabilities you can observe sit on its diagonal "
  "(the Born rule). Treating the three desiderata as the three levels of a qutrit, quantum rotations (SU(3)) can mix the "
  "deficits and shuffle their phases but never shrink their total, just as rotating a box does not change its size. "
  "The only rotations that look like anything on the observable probabilities are the 6 relabellings, which is the "
  "trilemma's own symmetry again. Unlike a qubit, whose states fill a round ball, a qutrit's states fill a lopsided "
  "shape: some directions that look allowed give a negative 'probability'."))
S.append(P("3.2  Inertia and the light cone", "h2"))
S.append(P("SU(3) preserves tr G (Remark 3.10). Allowing every invertible h in Definition 3.7, so that Ψ ↦ hΨ and "
           "G ↦ hGh† (a <i>congruence</i>), gives up the trace and keeps exactly what Sylvester's law of inertia keeps. "
           "Here n = |K| is 2 or 3: for |K| = 2 the deficit vector δ(v) = 1 − v and N(v) = Σ<sub>i</sub> δ(v)<sub>i</sub> are defined for "
           "v ∈ {0,1}<super>K</super> exactly as in Definition 3.1, and carriers are matrices Ψ ∈ ℂ<super>K×ℓ</super> as in Definition 3.7, with Δ¹ and SU(2) in place of Δ² and SU(3)."))
S.append(env("Definition", "3.11", "For a Hermitian matrix G, In(G) = (In<sub>+</sub>, In<sub>−</sub>, In<sub>0</sub>) counts its positive, negative "
             "and zero eigenvalues with multiplicity. For v ∈ {0,1}<super>K</super> the <i>diagonal carrier</i> of v is "
             "Ψ<sub>v</sub> = diag(δ(v)), with closure G<sub>v</sub> = diag(δ(v)).", tag=f"Lean: {M('encode')}, for |K| = 3"))
S.append(env("Proposition", "3.12", "(Inertia; |K| = 3.) (a) G<sub>v</sub> is positive semidefinite and In(G<sub>v</sub>) = (N(v), 0, 3 − N(v)). "
             "(b) For every h ∈ GL(3,ℂ) and every positive semidefinite G, hGh† is positive semidefinite of the same rank; in "
             "particular hG<sub>v</sub>h† has rank N(v). Hence N is a congruence invariant, "
             "and no congruence sends a vertex with N ≥ 1 to the two-state closure G<sub>(1,1,1)</sub> = 0. (c) Two positive semidefinite "
             "matrices are congruent iff they have equal rank. So the GL(3,ℂ)-orbits on the positive semidefinite cone are its four "
             "rank strata, and G<sub>v</sub>, G<sub>v′</sub> are congruent iff N(v) = N(v′): the orbits reproduce the layers 1 + 3 + 3 + 1 "
             "of Figure 1. (d) Congruence by a positive diagonal h = diag(h<sub>1</sub>, h<sub>2</sub>, h<sub>3</sub>) sends the Born weights "
             "of a closure G ≠ 0 from ω<sub>ii</sub> to h<sub>i</sub>²ω<sub>ii</sub> / Σ<sub>j</sub> h<sub>j</sub>²ω<sub>jj</sub>; it preserves which weights are zero and acts transitively on each "
             "open face of Δ².",
             tag=f"Lean: {M('encode_posSemidef')}, {M('encode_rank')}, {M('congr_rank')}, {M('congr_posSemidef')}, "
                 f"{M('N_congr_invariant')}, {M('no_congr_to_zero')}, {M('psd_cong_iff_rank')}, {M('psd_cong_normal_form')}, {M('dcong_born')}, {M('dcong_born_zero_iff')}, {M('face_transitive')}; Computation: {M('inertia_exact.py')} (exact characteristic polynomials, Arb root isolation); {M('inertia_check.py')}"))
S.append(proof("(a) The diagonal entries are the eigenvalues. (b) For ψ ∈ ℂ<super>3</super>, ψ†hGh†ψ = (h†ψ)†G(h†ψ) ≥ 0, and "
               "multiplying by invertible matrices does not change rank. For a positive semidefinite matrix In<sub>−</sub> = 0 and "
               "In<sub>+</sub> = rank; this is Sylvester's law of inertia in the semidefinite case. (c) If G is positive semidefinite of "
               "rank ℓ, the spectral decomposition gives G = ΨΨ† with Ψ ∈ ℂ<super>3×ℓ</super> of rank ℓ. Completing the columns of Ψ to a "
               "basis gives an invertible h with G = h diag(1, …, 1, 0, …, 0) h† (ℓ ones), so matrices of equal rank are congruent to "
               "the same diagonal matrix; the converse is (b). (d) (hGh†)<sub>ii</sub> = h<sub>i</sub>²G<sub>ii</sub>. Given states ω, ω′ whose Born weights have the "
               "same zero set, h<sub>i</sub> = (ω′<sub>ii</sub>/ω<sub>ii</sub>)<super>1/2</super> where ω<sub>ii</sub> &gt; 0 and h<sub>i</sub> = 1 elsewhere sends diag(ω) to diag(ω′)."))
S.append(env("Proposition", "3.13", "(Light cone; |K| = 2.) Write G ∈ Herm(2) as G = [[ζ<sub>0</sub> + ζ<sub>3</sub>, ζ<sub>1</sub> − iζ<sub>2</sub>], "
             "[ζ<sub>1</sub> + iζ<sub>2</sub>, ζ<sub>0</sub> − ζ<sub>3</sub>]] with ζ<sub>0</sub> ∈ ℝ and <b>ζ</b> = (ζ<sub>1</sub>, ζ<sub>2</sub>, ζ<sub>3</sub>) ∈ ℝ<super>3</super> (the coordinates of Proposition 3.9 for 2×2 matrices). "
             "(a) det G = ζ<sub>0</sub>² − |<b>ζ</b>|². G is positive semidefinite iff ζ<sub>0</sub> ≥ |<b>ζ</b>| (the closed future light cone), a positive "
             "semidefinite G has rank one iff ζ<sub>0</sub> = |<b>ζ</b>| &gt; 0 (a null vector), and G = 0 is the apex. For the diagonal closures of a dilemma, "
             "N = 2 is timelike, N = 1 is null and N = 0 is the apex. (b) Congruence by h ∈ SL(2,ℂ) preserves det G and the cone; this "
             "is the action of SL(2,ℂ) on Minkowski space through its double cover of the proper orthochronous Lorentz group, as in Baez [13], who treats 2×2 Hermitian matrices over each normed "
             "division algebra as Minkowski spacetime in this way. "
             "(c) h = diag(e<super>α/2</super>, e<super>−α/2</super>) acts as the boost of rapidity α along ζ<sub>3</sub>, and, when G<sub>11</sub>G<sub>22</sub> &gt; 0, adds "
             "2α to the log-odds log(G<sub>11</sub>/G<sub>22</sub>) of the Born weights.",
             tag=f"Lean: {M('herm2_exists_unique')}, {M('herm2_det')}, {M('herm2_posSemidef_iff')}, {M('herm2_rank_one_iff')}, {M('dilemma_light_cone')}, "
                 f"{M('SL2_cong')}, {M('paper_double_cover')} (with Physlib [14]), {M('boost_action')}, {M('boost_log_odds')}; Computation: {M('inertia_exact.py')}, {M('linalg_check.py')}; {M('inertia_check.py')}"))
S.append(proof("(a) Expanding gives the determinant. The eigenvalues are ζ<sub>0</sub> ± |<b>ζ</b>|, so both are ≥ 0 iff ζ<sub>0</sub> ≥ |<b>ζ</b>|; "
               "given ζ<sub>0</sub> ≥ |<b>ζ</b>|, exactly one vanishes iff ζ<sub>0</sub> = |<b>ζ</b>| &gt; 0. (b) det(hGh†) = |det h|² det G = det G, and congruence preserves "
               "semidefiniteness as in Proposition 3.12(b). (c) G<sub>11</sub> = ζ<sub>0</sub> + ζ<sub>3</sub> becomes e<super>α</super>(ζ<sub>0</sub> + ζ<sub>3</sub>) "
               "and G<sub>22</sub> = ζ<sub>0</sub> − ζ<sub>3</sub> becomes e<super>−α</super>(ζ<sub>0</sub> − ζ<sub>3</sub>), which is the boost of rapidity α "
               "in light-cone coordinates, while (hGh†)<sub>12</sub> = e<super>α/2</super>e<super>−α/2</super>G<sub>12</sub> = G<sub>12</sub>, so ζ<sub>1</sub> and ζ<sub>2</sub> are unchanged; the ratio G<sub>11</sub>/G<sub>22</sub> is multiplied by e<super>2α</super>."))
S.append(env("Proposition", "3.14", "(Bloch ball; |K| = 2.) (a) tr G = 2ζ<sub>0</sub>, so the states ω = G/tr G are the closures with "
             "ζ<sub>0</sub> = ½, the slice ζ<sub>0</sub> = ½ of the cone of Proposition 3.13. A Hermitian G with ζ<sub>0</sub> = ½ is positive semidefinite iff |<b>ζ</b>| ≤ ½ "
             "(the Bloch ball; the usual Bloch vector is 2<b>ζ</b>), and then has rank one iff |<b>ζ</b>| = ½ (the Bloch sphere of pure states). "
             "(b) The dilemma rows, with closures diag(1,0) and diag(0,1), are the poles <b>ζ</b> = (0, 0, ±½). The vertex with N = 2 has "
             "closure G = I, whose state I/2 is the centre <b>ζ</b> = 0. A positive semidefinite closure with ζ<sub>0</sub> = 0 is 0, so the "
             "two-state closure, the apex of the cone, has no state. (c) The boost h of Proposition 3.13(c) sends amplitudes (ψ<sub>1</sub>, ψ<sub>2</sub>) ∈ ℂ<super>2</super> "
             "to (e<super>α/2</super>ψ<sub>1</sub>, e<super>−α/2</super>ψ<sub>2</sub>). It fixes both poles, and it multiplies the ratio ψ<sub>1</sub>/ψ<sub>2</sub> "
             "by e<super>α</super>.",
             tag=f"Lean: {M('herm2_trace')}, {M('bloch_ball')}, {M('bloch_sphere')}, {M('bloch_north')}, {M('bloch_south')}, {M('bloch_centre')}, "
                 f"{M('apex_of_trace_zero')}, {M('boost_mulVec')}, {M('boost_fixes_poles')}, {M('boost_dilation')}; {M('bloch_check.py')}"))
S.append(proof("(a) The diagonal entries sum to 2ζ<sub>0</sub>; put ζ<sub>0</sub> = ½ in Proposition 3.13(a). (b) Substitute; for ζ<sub>0</sub> = 0 "
               "Proposition 3.13(a) gives |<b>ζ</b>| ≤ 0. (c) h is diagonal, and (e<super>α/2</super>ψ<sub>1</sub>)/(e<super>−α/2</super>ψ<sub>2</sub>) = e<super>α</super>ψ<sub>1</sub>/ψ<sub>2</sub>."))
S.append(P("More generally, an invertible h = (h<sub>jk</sub>) sends the ratio ψ<sub>1</sub>/ψ<sub>2</sub> (∞ when ψ<sub>2</sub> = 0) to "
           "(h<sub>11</sub>ψ<sub>1</sub> + h<sub>12</sub>ψ<sub>2</sub>)/(h<sub>21</sub>ψ<sub>1</sub> + h<sub>22</sub>ψ<sub>2</sub>), a Möbius transformation of the ratio. Under congruence, SL(2,ℂ) therefore moves pure "
           "dilemma states around the Bloch sphere, viewed as the Riemann sphere, by Möbius transformations. The h ∈ SL(2,ℂ) whose "
           "Möbius maps fix both rows (ratios ∞ and 0) are exactly h = diag(λ, λ<super>−1</super>), λ ∈ ℂ<super>×</super>, acting by w ↦ λ²w (fixing ∞ forces h<sub>21</sub> = 0 and fixing 0 forces h<sub>12</sub> = 0); the boosts of Proposition 3.13(c) are the case λ = e<super>α/2</super> &gt; 0, and |λ| = 1 gives the rotations about the ζ<sub>3</sub>-axis."))
S.append(eli("the Bloch ball",
  "Fix the total size of the deficit and the light cone of Proposition 3.13 becomes a solid ball, the Bloch ball of quantum "
  "computing. Its surface holds the 'pure' states. The dilemma's two rows, each missing one goal, sit at the north and south "
  "poles, and the state missing both goals sits at the centre. The resolved state, with nothing missing, has no size to fix, "
  "so it is not in the ball at all. A boost slides every other point along its meridian towards a pole. In relativity this "
  "is how a moving observer sees the sky: the directions of incoming light rays form a sphere, and a Lorentz boost moves them "
  "around it in the same way."))
S.append(env("Proposition", "3.15", "Proposition 3.12 identifies the deficit number with the positive index of inertia of the "
             "closure. A resolution step set<sub>i</sub> (Definition 5.2) with v<sub>i</sub> = 0 that is not blocked lowers N, so by Proposition 3.12(b) it is not induced by any "
             "invertible congruence on closures and needs a non-invertible map, such as a coordinate projection. This parallels Theorem 5.4, where the only invertible moves are the relabellings, "
             "although the two statements concern different models. Unlike SU(3), GL(3,ℂ) does not preserve tr G, so the size of "
             "the deficit is not a congruence invariant; only its rank is. For |K| = 3 the determinant on Herm(3) is a homogeneous "
             "cubic (Proposition 3.9), and the positive semidefinite cone of Herm(3) is not linearly isomorphic to a Lorentz cone: it has 4-dimensional faces {G ≥ 0 : range G ⊆ L}, dim L = 2, each a copy of the positive semidefinite cone of Herm(2), whereas every proper nonzero face of a Lorentz cone is a ray. The boundary of "
             "the positive semidefinite cone of Herm(3) lies in the cubic hypersurface det G = 0, which congruence by SL(3,ℂ) "
             "preserves because det(hGh†) = |det h|² det G (checked exactly in inertia_exact.py). Over the octonions the corresponding cubic is the "
             "determinant of the exceptional Jordan algebra of 3×3 Hermitian octonionic matrices, preserved by the real form E<sub>6(−26)</sub> [13]."))
S.append(proof('The first statements follow from Proposition 3.12(b) and det(hGh†) = |det h|² det G. The faces of the positive semidefinite cone are the sets {G ≥ 0 : range G ⊆ L} for subspaces L; for dim L = 2 they are linearly isomorphic to the positive semidefinite cone of Herm(2), of dimension 4. A Lorentz cone is strictly convex, so its proper nonzero faces are rays, and linear isomorphisms preserve faces and their dimensions.'))
S.append(eli("light cones and odds",
  "For two goals, the possible closures fill a cone shaped exactly like the light cone of special relativity. A dilemma's "
  "rows, each missing one goal, sit on the surface like light rays; a state missing both goals sits inside, like a massive "
  "particle; and the resolved state is the tip. Re-weighting the two deficits is, up to an overall scale, a Lorentz boost, and on the observable "
  "probabilities the boost multiplies the odds by a fixed factor, the same arithmetic as a Bayesian update by a "
  "likelihood ratio. Sylvester's law of inertia says that no invertible change of coordinates changes how many "
  "independent deficits there are: they can be stretched and mixed, but none can be made to disappear."))
S.append(table([
    ["Group", "Acts on", "Assumption needed beyond the data", "Result"],
    ["S<sub>3</sub>", "{0,1}<super>3</super>", "none", "stabiliser of R in B<sub>3</sub> (Prop. 3.3)"],
    ["B<sub>3</sub>", "{0,1}<super>3</super>", "single-coordinate flips are admissible moves", "18 elements reach (1,1,1); all contain a flip"],
    ["SO(3)", "S² ⊂ ℝ³", "deficits combine through μ", "no action on Δ² making μ equivariant (Prop. 3.5)"],
    ["SU(3)", "S⁵ ⊂ ℂ³; carriers Ψ, closures ΨΨ†", "μ, plus complex amplitudes", "no action on Δ² making μ equivariant; on Born weights only the Weyl group S<sub>3</sub> (Prop. 3.8)"],
    ["GL(3,ℂ)", "closures G, by congruence", "complex amplitudes, non-unitary rescaling", "orbits on the semidefinite cone are the rank strata; G<sub>v</sub> lies in stratum N(v) (Prop. 3.12(c))"],
    ["SL(2,ℂ)", "Herm(2), for |K| = 2", "as for GL(3,ℂ)", "Lorentz action; dilemma rows are null, resolution is the apex (Prop. 3.13)"],
    ["SE(3)", "ℝ³", "translations of satisfaction vectors", "7/8 of translations by vectors in [−1,1]³ move ρ<sub>1</sub> out of the cube"],
], [0.65 * inch, 0.95 * inch, 2.15 * inch, W - 3.75 * inch], "Candidate symmetry groups for the trilemma (the SL(2,ℂ) row concerns dilemmas)."))

# ============================================================ 4 partial
S.append(P("4  Partial satisfaction", "h1"))
S.append(P("Allow each desideratum to be satisfied to a degree z<sub>i</sub> ∈ [0,1]. The binary data do not determine "
           "what the one-state constraint becomes. We compare three readings."))
S.append(env("Definition", "4.1", "Order [0,1]<super>3</super> componentwise, with join z ∨ z′ the componentwise maximum. Let "
             "<b>C</b> = {z : z<sub>1</sub>+z<sub>2</sub>+z<sub>3</sub> ≤ 2} (<i>budget</i> reading); <b>U</b> = {z : min<sub>i</sub> "
             "z<sub>i</sub> = 0} (<i>sacrifice</i> reading); ℳ = {z ∈ [0,1]² × {0,1} : z<sub>1</sub>+z<sub>2</sub>+z<sub>3</sub> "
             "≤ 2} (<i>mixed</i> reading: H stays binary). For <b>Y</b> ⊆ [0,1]<super>3</super> write val(<b>Y</b>) = sup<sub>z∈<b>Y</b></sub> min<sub>i</sub> z<sub>i</sub>.",
             tag=f"Lean: {M('Pset')} = <b>C</b>, {M('Qset')} = <b>U</b>"))
S.append(env("Proposition", "4.2", "(a) <b>U</b> ⊊ <b>C</b>, and <b>C</b> and <b>U</b> are down-closed; hence z, z′ have an upper bound in <b>Y</b> ∈ {<b>C</b>, <b>U</b>} "
             "iff z ∨ z′ ∈ <b>Y</b>. (b) The maximal elements of <b>C</b> are the points with z<sub>1</sub>+z<sub>2</sub>+z<sub>3</sub> = 2, "
             "including the barycentre (⅔, ⅔, ⅔); those of <b>U</b> are exactly ρ<sub>1</sub>, ρ<sub>2</sub>, ρ<sub>3</sub>; those "
             "of ℳ are {z : z<sub>1</sub> + z<sub>2</sub> = 1, z<sub>3</sub> = 1} ∪ {(1,1,0)}. (c) (½, ½, 0) and (0, ½, ½) have a join in <b>C</b> but no upper bound "
             "in <b>U</b>; <b>U</b> is not convex. (d) val(<b>C</b>) = ⅔, val(<b>U</b>) = 0, val(ℳ) = ½ (attained at (½, ½, 1)). (e) (1,1,1) lies in "
             "none of <b>C</b>, <b>U</b>, ℳ.",
             tag=f"Lean (a–c): {M('P_down')}, {M('Q_down')}, {M('bary_not_in_Q')}, {M('join_iff')}, {M('P_maximal_iff')}, {M('bary_maximal')}, {M('Q_maximal_iff')}, "
                 f"{M('join_P_not_Q')}, {M('Q_not_convex')}; (b) for ℳ, (d), (e) and <b>U</b> ⊆ <b>C</b>: proof below; Computation: "
                 f"{M('partial_exact.py')} (exact LP optima with dual certificates); numerical: {M('partial_check.py')}"))
S.append(proof("If min<sub>i</sub> z<sub>i</sub> = 0 then z<sub>1</sub>+z<sub>2</sub>+z<sub>3</sub> ≤ 2, so <b>U</b> ⊆ <b>C</b>; (1,1,1) has coordinate sum 3 &gt; 2 and minimum 1, which gives (e). For ℳ: if z<sub>3</sub> = 1 then z<sub>1</sub>+z<sub>2</sub> ≤ 1, with maximal points on z<sub>1</sub>+z<sub>2</sub> = 1; "
               "if z<sub>3</sub> = 0 the unique maximal point is (1,1,0), which is incomparable with every point having "
               "z<sub>3</sub> = 1 and z<sub>1</sub> + z<sub>2</sub> = 1. val: on <b>C</b>, 3·min<sub>i</sub> z<sub>i</sub> ≤ z<sub>1</sub>+z<sub>2</sub>+z<sub>3</sub> ≤ 2 gives ⅔, "
               "attained at the barycentre; on ℳ with z<sub>3</sub> = 1, 2·min(z<sub>1</sub>, z<sub>2</sub>) ≤ z<sub>1</sub>+z<sub>2</sub> ≤ 1, and with "
               "z<sub>3</sub> = 0 the minimum is 0."))
S.append(fig("f_extensions", W, "Left: the slice z<sub>H</sub> = 1 of <b>C</b> (shaded) and of <b>U</b> (axes). Right: val of each reading."))
S.append(eli('budget versus triage', 'Splitting a fixed budget among three departments lets everyone get two-thirds of what they wanted (reading <b>C</b>). Triage, where someone must get nothing, does not (reading <b>U</b>). Both readings agree when everything is all-or-nothing and disagree as soon as partial success counts. Which one models a given situation depends on whether each goal has a threshold below which it is simply lost.'))
S.append(env("Remark", "4.3", "The poster's slogan that every one-state path sacrifices at least one desideratum is the "
             "reading <b>U</b>. Under <b>C</b> the barycentre is a maximal, symmetric compromise. The data do not decide between "
             "the readings; that depends on whether each desideratum has a threshold below which it counts as lost."))
S.append(env("Lemma", "4.4", "If W ≥ 0 is a column-stochastic 3×3 matrix and W<super>−1</super> ≥ 0, then W is a permutation "
             "matrix. Consequently, if Q ≠ 0 is a Markov generator (off-diagonal entries ≥ 0, columns summing to 0) and "
             "t &gt; 0, then exp(−tQ) has a negative entry: {exp(tQ)}<sub>t≥0</sub> is a semigroup, not a group, and the "
             "unit group of the monoid of stochastic matrices is S<sub>3</sub>.", tag=f"Lean (any finite size): {M('stochastic_inv_nonneg_perm')}, {M('exp_neg_generator_has_neg_entry')}, {M('exp_generator_stochastic')}, {M('exp_generator_semigroup')}, {M('exp_generator_no_stochastic_inverse')}, {M('unitsEquivS3')}; illustrated in {M('trilemma_test.py')}"))
S.append(proof("If W<sub>ik</sub> &gt; 0 then Σ<sub>l</sub> W<sub>il</sub>(W<super>−1</super>)<sub>lj</sub> = 0 for j ≠ i, a sum of "
               "nonnegative terms, forces row k of W<super>−1</super> to vanish off column i; row k is nonzero, so each column of W "
               "has exactly one nonzero entry, W is monomial, and column sums 1 make it a permutation. Put c<sub>Q</sub> = max<sub>i</sub> |Q<sub>ii</sub>|, so that Q + c<sub>Q</sub>I ≥ 0; then "
               "exp(tQ) ≥ e<super>−c<sub>Q</sub>t</super>(I + t(Q + c<sub>Q</sub>I)) entrywise, and since <b>1</b>ᵀQ = 0, exp(tQ) is stochastic with positive diagonal. Also exp(−tQ) has column sums 1, so "
               "it is stochastic iff nonnegative; in that case it is a stochastic inverse of exp(tQ), which by the first part is a permutation with positive diagonal, i.e. I; hence the off-diagonal entries of Q vanish and Q = 0."))
S.append(eli('why mixing cannot be undone', 'A drop of ink spreads through water but never gathers itself back together. Lemma 4.4 is the matrix version of this: a process that only ever moves probability around, and never makes it negative, can be run backwards in the same way only if it was a pure relabelling. Everything else is a one-way street, which is the second law of thermodynamics in miniature.'))
S.append(fig("m_markov", W, "A random Markov generator Q, exp(0.5Q) (stochastic) and exp(−0.5Q) (negative entries highlighted)."))

# ============================================================ 5 monoids
S.append(P("5  Moves and transformation monoids", "h1"))
S.append(P("Sections 2 to 4 are static: they describe which combinations of desiderata are possible. Here we add "
           "dynamics. A state records which desiderata currently hold and whether the poster's precondition is in force; "
           "a move changes the state, and most moves cannot be undone. Composites of moves therefore form a monoid rather "
           "than a group, and the natural questions are monoid-theoretic: which composites are invertible (Theorem 5.4), "
           "whether the order of moves matters (Proposition 5.6), and how the monoids of the one-state and two-state "
           "regimes differ (Table 2). Section 5.1 replaces the discrete moves by flows and computes the advantage of "
           "meeting the precondition first (Proposition 5.9)."))
S.append(env("Definition", "5.1", "A <i>state</i> is (v, g) ∈ Ω = {0,1}<super>3</super> × {0,1}, where g = 1 records that the "
             "poster's precondition (an ongoing violation that must be stopped first) is in force. Let "
             "Ω<sub>1</sub> = {(v, g) : N(v) ≥ 1} (14 states) and Ω<sub>2</sub> = Ω (16 states). A <i>regime</i> is "
             "r = (s, γ) with s ∈ {1, 2} (one-state or two-state) and γ ∈ {ignored, enforced} (the guard)."))
S.append(env("Definition", "5.2", "The <i>moves</i> on Ω<sub>s</sub> are: clr<sub>i</sub>(v, g) = (v[i ↦ 0], g) "
             "(sacrifice i); pre(v, g) = (v, 0) (meet the precondition); τ(v, g) = (v∘τ<super>−1</super>, g) for τ ∈ S<sub>3</sub>, "
             "generated by (12) and (23); and set<sub>i</sub>(v, g) = (v[i ↦ 1], g) (resolve i) provided (γ = ignored or "
             "g = 0) and the result lies in Ω<sub>s</sub>. Otherwise set<sub>i</sub> is <i>blocked</i>. Words compose left to "
             "right: (w;w′)(o) = w′(w(o)).", tag=f"Lean: {M('Gen')}, {M('step')}; Lean writes {M('P')} for pre and {M('t01')}, {M('t12')}, and multiplies maps right to left, so its M<sub>r</sub> is the opposite monoid, which has the same order, idempotents and J-classes"))
S.append(env("Definition", "5.3", "M<sub>r</sub> is the monoid of total self-maps of Ω<sub>s</sub> generated by the moves, a "
             "blocked set<sub>i</sub> acting as the identity; M<sub>r</sub><super>⊥</super> is the monoid of partial self-maps, "
             "a blocked set<sub>i</sub> being undefined. In a monoid M, Green's relation J is w J w′ iff MwM = Mw′M [15], with J-classes its classes; the "
             "<i>minimal ideal</i> is the least nonempty two-sided ideal, a single J-class.", tag=f"Lean: {M('step_feas')} (Ω<sub>s</sub> is invariant), {M('minimal_ideal_single_J')}, {M('Kset_Jclass')}"))
S.append(env("Theorem", "5.4", "In every regime, a word acts on Ω<sub>s</sub> as a total injective map iff it acts as some τ ∈ S<sub>3</sub>; "
             "all six permutations occur and act faithfully. Hence the group of units of M<sub>r</sub> is S<sub>3</sub>.",
             tag=f"Lean: {M('injective_word_is_perm_word')}, {M('units_eq_S3')}, {M('S3_realised')}, {M('act_faithful')} "
                 f"(Trilemma.lean, total maps); partial maps, units only: {M('binary_check.py')}"))
S.append(eli('one-way moves', "A group assumes every move can be undone. Many real moves cannot: an egg cannot be unscrambled, an irreversible chemical reaction does not run backwards, and erasing a computer's memory destroys information (Landauer's principle ties this to heat). Collections of moves that can be composed but not always undone are monoids. Theorem 5.4 says that the only undoable moves here are the 6 relabellings."))
S.append(env("Proposition", "5.5", "(a) In one-state regimes (1,1,1,g) ∉ Ω<sub>1</sub>; in two-state regimes (1,1,1,0) is "
             "reached from every state by pre;set<sub>1</sub>;set<sub>2</sub>;set<sub>3</sub>. (b) Only pre changes g. "
             "(c) With the guard enforced, along any word starting at a state with g = 1, set<sub>i</sub> acts as the identity "
             "before the first pre; in two-state regimes, every word reaching (1,1,1,·) from (v, 1) with v ≠ (1,1,1) contains pre.",
             tag=f"Lean: {M('one_state_unreachable')}, {M('two_state_reachable')}, {M('guard_only_P')}, "
                 f"{M('set_inert_before_P')}, {M('reaching_word_contains_P')}; brute force, words of length ≤ 6: "
                 f"4,185,097 pairs, {M('binary_check.py')}"))
S.append(P("Proposition 5.5 is close to tautological: the rules were written so that it holds. Its role is to "
           "certify that the encoding says what the poster says. The following two statements are not built in."))
S.append(env("Proposition", "5.6", "(a) For each i and each s ∈ {1, 2}, pre and set<sub>i</sub> commute on Ω<sub>s</sub> iff the "
             "guard is ignored. (b) In one-state total maps set<sub>i</sub> and set<sub>j</sub> (i ≠ j) need not commute: from "
             "(0,0,1,0), set<sub>1</sub>;set<sub>2</sub> ends at ρ<sub>2</sub> and set<sub>2</sub>;set<sub>1</sub> at ρ<sub>1</sub>. "
             "As partial maps they commute.",
             tag=f"Lean: {M('P_set_commute_iff')}, {M('commutation_table')}; partial maps: {M('binary_check.py')}"))
S.append(eli('order matters', 'Socks then shoes is not shoes then socks. In the one-state system, which desideratum you restore first decides which row you end up in, because the budget runs out. Similarly, a surgeon stops the bleeding before operating. The precondition move pre plays that role, and Proposition 5.9 measures exactly how much is gained by doing it first.'))
S.append(P("So in the total-map encoding the order of resolution decides which row is reached; this effect depends on "
           "the identity-on-blocked convention and disappears for partial maps."))
S.append(table([
    ["Regime r", "|M<sub>r</sub>|", "idempotents", "J-classes", "minimal ideal", "|M<sub>r</sub><super>⊥</super>|"],
    ["one-state, ignored", "1106", "202", "10", "7 constants onto feasible g = 0 states", "381"],
    ["one-state, enforced", "17063", "1480", "59", "the same 7", "391"],
    ["two-state, ignored", "172", "54", "8", "8 constants onto g = 0 states, incl. (1,1,1,0)", "172"],
    ["two-state, enforced", "725", "91", "30", "the same 8", "200"],
], [1.2 * inch, 0.55 * inch, 0.75 * inch, 0.65 * inch, W - 3.85 * inch, 0.7 * inch],
    f"Monoid invariants [Lean: {M('card_M')}, {M('card_idempotents')}, {M('card_Jclasses')}, {M('minimal_ideal')}, {M('minimal_ideal_single_J')}, {M('card_MP')}, {M('MPk_iso')}, "
    f"by kernel-checked certificates; {M('binary_check.py')}]. The partial-map monoid of Section 6, built on all 16 "
    f"states, restricts isomorphically to M<sub>r</sub><super>⊥</super> (same orders) [Computation: {M('check_category.py')}; the one-state orders 381 and 391 "
    f"are also {M('card_MP_Ign')}, {M('card_MP_Enf')}]."))
S.append(fig("f_monoid", 5.2 * inch, "Orders and idempotent counts of the four monoids M<sub>r</sub> (log scale)."))
S.append(P("5.1  Continuous models", "h2"))
S.append(env("Definition", "5.7", "A continuous state is (z, θ) ∈ [0,1]<super>3</super> × [0,1], with deficits y = (1,1,1) − z and "
             "guard level θ. Fix rates κ, β &gt; 0 and put Γ = 1 − θ if the guard is enforced, Γ = 1 if ignored. The "
             "precondition field is ξ<sub>pre</sub>: θ′ = −βθ. The resolution field in two-state is ξ<sub>res</sub>: "
             "z<sub>i</sub>′ = κΓy<sub>i</sub>. In one-state, <i>Model I</i> is z<sub>i</sub>′ = κΓy<sub>i</sub>(2 − Σz) and "
             "<i>Model II</i> is the projection of κΓy onto the tangent cone of {Σz ≤ 2}. Deficit shares are "
             "η<sub>i</sub> = y<sub>i</sub>/Σy.", tag=f"Computation: {M('flows_arb.py')} (closed forms checked exactly); numerical: {M('continuous_check.py')}"))
S.append(env("Proposition", "5.8", "Let Γ ≥ 0 be continuous on [0,∞) (in (b) extend it to t &lt; 0 by Γ(0); only t ≥ 0 enters). (a) In Model I, if y<sub>j</sub>(0) ≠ 0 then "
             "y<sub>j</sub> never vanishes and the ratios y<sub>i</sub>/y<sub>j</sub> are first integrals, so, since Σy(0) ≥ y<sub>j</sub>(0) &gt; 0 for y(0) ∈ [0,1]<super>3</super>, the shares η are defined and constant along trajectories. "
             "(b) In Model II, suppose Σz(0) ≤ 2 and κ∫<sub>0</sub><super>t</super>Γ → ∞. "
             "A solution (a continuous y on [0,∞) whose right derivative equals the projected field at every t ≥ 0; in general it has a corner where it reaches the face and is not differentiable there) exists, is unique and stays in [0,1]<super>3</super> when it starts there; η is constant until the first time t<sub>*</sub> with "
             "κ∫<sub>0</sub><super>t<sub>*</sub></super>Γ = log Σy(0), the trajectory stays on the face Σz = 2 from then on, and η(t) → (⅓, ⅓, ⅓) as t → ∞. "
             "(c) If the guard is enforced, θ ≡ 1 and ξ<sub>pre</sub> is not run, every state is fixed in both models.",
             tag=f"Lean: {MI1}, {MI2}, {M('projT_min')}, {M('Ysol_isSol')}, {M('IsSol.eq_Ysol')}, "
                 f"{M('IsSol.mem_box')}, {M('exists_first_hit')}, {M('IsSol.hitting')}, {M('IsSol.shares_before')}, {M('IsSol.stays_on_face')}, {M('IsSol.shares_tendsto')}, {M('modelI_fixed')}, {M('IsSol.fixed')}; Computation: {M('flows_arb.py')}; numerical: {M('continuous_check.py')}"))
S.append(fig("f_flows", W, "Deficit shares under Model I (left) and Model II (right) for six starts; gray: start, orange: limit."))
S.append(env("Proposition", "5.9", "(Two-state, guard enforced; initial guard level θ<sub>0</sub>, initial deficits y<sub>i</sub>(0).) "
             "Let z<super>pre;res</super> result from flowing ξ<sub>pre</sub> for time t<sub>pre</sub> and then ξ<sub>res</sub> for time "
             "t<sub>res</sub>, and z<super>res;pre</super> from the reverse order. Then z<sub>i</sub><super>pre;res</super> − z<sub>i</sub><super>res;pre</super> = "
             "y<sub>i</sub>(0)[exp(−κ(1 − θ<sub>0</sub>)t<sub>res</sub>) − exp(−κ(1 − θ<sub>0</sub>e<super>−βt<sub>pre</sub></super>)t<sub>res</sub>)] ≥ 0, with equality iff θ<sub>0</sub>y<sub>i</sub>(0)t<sub>pre</sub>t<sub>res</sub> = 0, "
             "and the difference is κβθ<sub>0</sub>y<sub>i</sub>(0)t<sub>pre</sub>t<sub>res</sub> plus a remainder that is O(‖(t<sub>pre</sub>, t<sub>res</sub>)‖³) as (t<sub>pre</sub>, t<sub>res</sub>) → 0. "
             "The Lie bracket is [ξ<sub>pre</sub>, ξ<sub>res</sub>] = βκθ(0, y<sub>1</sub>, y<sub>2</sub>, y<sub>3</sub>) in the coordinates (θ, z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>), with [X, Y] = DY·X − DX·Y (Mathlib's VectorField.lieBracket), "
             "which vanishes when the guard is ignored. Write adv<sub>i</sub> for this difference.",
             tag=f"Lean: {M('PR_of_solutions')}, {M('RP_of_solutions')}, {M('delta_formula')}, {M('delta_nonneg')}, {M('delta_eq_zero_iff')}, "
                 f"{M('delta_isBigO')}, {M('lieBracket_P_R')}, {M('lieBracket_P_Rfree')}; Computation: {M('flows_arb.py')} (closed forms, Arb signs); {M('continuous_check.py')}"))
S.append(proof("With the guard enforced, y′ = −κ(1 − θ)y and θ′ = −βθ are linear. Running ξ<sub>pre</sub> first gives θ = "
               "θ<sub>0</sub>e<super>−βt<sub>pre</sub></super> and then y<sub>i</sub> = y<sub>i</sub>(0)exp(−κ(1 − θ<sub>0</sub>e<super>−βt<sub>pre</sub></super>)t<sub>res</sub>); "
               "the reverse gives y<sub>i</sub>(0)exp(−κ(1 − θ<sub>0</sub>)t<sub>res</sub>), and ξ<sub>pre</sub> does not change y. Subtract."))
S.append(eli('measuring the head start', "Two processes run one after the other: lifting the precondition (rate β) and restoring desiderata (rate κ). The formula says how much further you get by lifting the precondition first. The gain is zero if there was nothing to lift, and it grows with both durations, roughly in proportion to their product at first. The Lie bracket is the physicist's measure of how much two motions fail to commute, as with rotating a book about two different axes."))
S.append(fig("f_order", W, "Left: the advantage adv<sub>i</sub> of Proposition 5.9 for κ = β = θ<sub>0</sub> = y<sub>i</sub>(0) = 1. Right: adv<sub>i</sub> against "
             "t<sub>pre</sub> at t<sub>res</sub> = 2 for three initial guard levels."))
S.append(env("Proposition", "5.10", "Flows of Lipschitz fields are injective, so Model I and two-state flows lose no information "
             "in finite time; they are irreversible only in that their image shrinks. Model II is not Lipschitz and merges "
             "states in finite time: when Γ ≡ 1, every point with z<sub>1</sub> = z<sub>2</sub> = z<sub>3</sub> &lt; ⅔ reaches the face at (⅔, ⅔, ⅔) at time ln(3(1 − z<sub>1</sub>))/κ (Proposition 5.8(b)); on the face the field is z′ = κ(y − (Σy/3)(1,1,1)), which vanishes there, so all these points coincide from the latest of these times on."))

# ============================================================ 6 categories
S.append(proof('Flows of Lipschitz fields are injective by uniqueness of solutions. The arrival time is Proposition 5.8(b); on the face the field is the one displayed, which vanishes at (⅔, ⅔, ⅔), so a point that has arrived stays there.'))
S.append(P("6  Categories of moves", "h1"))
S.append(P("A monoid of moves forgets where a move starts. A category keeps that information: its objects are states and "
           "its morphisms are routes between them. We use three categories that remember different amounts about a "
           "route: the sequence of moves it uses (<b>Path</b>), only whether a route exists (<b>Reach</b>), or the composite "
           "map it realises (<b>Act</b>). Comparing the one-state and two-state systems then becomes a question about one "
           "functor, the inclusion ι between categories of reachable states, and adjoints give a precise sense to the claim "
           "that, when the precondition is enforced, the two-state system contains something the one-state system cannot "
           "reach; when it is ignored, the inclusion is an equivalence (Theorem 6.3)."))
S.append(env("Definition", "6.1", "Fix a regime r. The objects of each category below are the 16 states of Ω. "
             "(a) The <i>free category</i> <b>Path</b><sub>r</sub> is the path category of the quiver with one arrow from o to "
             "the image of o under each move defined at o, including all six τ ∈ S<sub>3</sub>. (b) The <i>thin category</i> <b>Reach</b><sub>r</sub> "
             "is the preorder o ≤ o′ iff <b>Path</b><sub>r</sub>(o, o′) ≠ ∅. (c) The <i>action category</i> <b>Act</b><sub>r</sub> is the "
             "category of elements of M̃<sub>r</sub><super>⊥</super> acting on Ω: <b>Act</b><sub>r</sub>(o, o′) = {w ∈ M̃<sub>r</sub><super>⊥</super> : w(o) = o′}. "
             "Here the moves of Definition 5.2 are applied by the same formulas on all of Ω, with set<sub>i</sub> blocked unless "
             "(γ = ignored or g = 0) and the result lies in Ω<sub>s</sub>, and M̃<sub>r</sub><super>⊥</super> is the monoid of partial "
             "self-maps of Ω they generate. For s = 2, M̃<sub>r</sub><super>⊥</super> = M<sub>r</sub><super>⊥</super>; for s = 1, "
             "restriction to Ω<sub>1</sub> is an isomorphism onto M<sub>r</sub><super>⊥</super> (equal orders, Table 2). In one-state "
             "regimes no state of Ω<sub>1</sub> has an arrow to (1,1,1,g). Morphisms are written w.",
             tag=f"Lean: {M('Paths (Obj r)')}, {M('Th')}, {M('reach_iff')}; <b>Act</b><sub>r</sub> is built at monoid level only; categories of elements as in [16]"))
S.append(env("Theorem", "6.2", "An element of M̃<sub>r</sub><super>⊥</super> is invertible iff it acts as some τ ∈ S<sub>3</sub>, "
             "and S<sub>3</sub> acts faithfully. Hence the core (maximal subgroupoid) of <b>Act</b><sub>r</sub> is the action "
             "groupoid of S<sub>3</sub> on Ω. The core of <b>Path</b><sub>r</sub> is discrete.",
             tag=f"Lean: {M('word_invertible_iff')}, {M('act_faithful')} (Binary.lean); the groupoid step is immediate"))
S.append(eli('maps of routes', 'A category here is a map: states are towns and moves are roads. The thin category only records whether you can get from one town to another. The action category also records which journeys count as the same journey. The core, made of the roads you can always drive back along, is just the 6 relabellings again.'))
S.append(env("Theorem", "6.3", "Let ι be the inclusion of the full subcategory of <b>Reach</b><sub>(1,γ)</sub> on the 14 states of Ω<sub>1</sub> "
             "into <b>Reach</b><sub>(2,γ)</sub>. ι is fully faithful and has a left adjoint for both values of γ, sending (1,1,1,g) to (1,1,0,g). If the guard is "
             "ignored, ι also has a right adjoint and is an equivalence. If the guard is enforced, ι has no right adjoint "
             "and is not essentially surjective; the obstruction is the object (1,1,1,1), which no one-state object "
             "reaches.", tag=f"Lean: {M('incl_reflects')}, {M('gc_left')}, {M('gc_right_unguarded')}, "
                            f"{M('incl_essSurj_unguarded')}, {M('no_right_adjoint_guarded')}, {M('incl_not_essSurj_guarded')}"))
S.append(eli('same map or not', "An equivalence of categories means two maps are the same up to renaming. Ignoring the precondition, the one-state and two-state route maps are the same in that sense; enforcing it, the two-state map has one genuinely new town, 'everything satisfied, precondition still in force', that no one-state route reaches. A reflection is a best one-way approximation, like rounding to the nearest allowed value."))
S.append(env("Proposition", "6.4", "(a) N is neither monotone nor antitone on <b>Reach</b><sub>r</sub>. (b) N is a functor from paths of "
             "moves other than clr to (ℕ, ≥), and from paths of moves other than set to (ℕ, ≤). (c) In <b>Act</b><sub>r</sub>, "
             "clr<sub>1</sub>;set<sub>1</sub> = set<sub>1</sub>, so 'contains no sacrifice' is not a property of morphisms.",
             tag=f"Lean: {M('N_not_functorial')}, {M('N_res_functor')}, {M('N_sac_functor')}, {M('sacrifice_not_invariant')}"))
S.append(env("Proposition", "6.5", "No identity-on-objects functor <b>Act</b><sub>(1,γ)</sub> → <b>Act</b><sub>(2,γ)</sub> sends each generator to "
             "the generator of the same name, for either γ. For instance clr<sub>1</sub>;set<sub>1</sub>;set<sub>2</sub> = "
             "set<sub>1</sub>;set<sub>2</sub>;clr<sub>3</sub> holds in M̃<sub>(1,γ)</sub><super>⊥</super> but not in "
             "M̃<sub>(2,γ)</sub><super>⊥</super>.", tag=f"Lean: {M('no_gen_functor')}, {M('eq_one_state')}, {M('ne_two_state')}, {M('card_E_sub_card_MP')}; {M('clash.py')}, {M('check_category.py')}"))
S.append(P("In the computation, let Pair<sub>γ</sub> ⊆ M̃<sub>(1,γ)</sub><super>⊥</super> × M̃<sub>(2,γ)</sub><super>⊥</super> be the submonoid "
           "generated by pairs of same-name generators; Pair<sub>γ</sub> projects onto M̃<sub>(1,γ)</sub><super>⊥</super>, and "
           "|Pair<sub>γ</sub>| − |M̃<sub>(1,γ)</sub><super>⊥</super>| = 87 for both guard settings. A monoid homomorphism M̃<sub>(1,γ)</sub><super>⊥</super> → M̃<sub>(2,γ)</sub><super>⊥</super> fixing the generators would require this to be 0. A functor is constrained only by elements defined at some state: 15 of the 87 lie over the empty partial map, which is no morphism of <b>Act</b><sub>(1,γ)</sub>, and the other 72 lie over nonempty elements, so some nonempty element has two images, which already rules out the functor [Computation: clash_split.py]."))
S.append(env("Proposition", "6.6", "The full subcategory on {g = 0} is reflective in <b>Reach</b><sub>r</sub>, with unit given by pre. "
             "It is not reflective in <b>Act</b><sub>r</sub> with unit pre<sub>o</sub>: for g(o) = 1 every w with g(w(o)) = 0 has the "
             "form w<sub>1</sub>;pre;w<sub>2</sub>, so w;pre = w. Taking w = pre<sub>o</sub>, both id and pre (distinct) satisfy pre<sub>o</sub>;w̄ = pre<sub>o</sub>, "
             "so the factorisation is not unique; the same argument applies to any candidate unit.",
             tag=f"Lean: {M('P_reflector')}, {M('factor_through_P')}, {M('P_idempotent_not_id')}; {M('check_category.py')}"))
S.append(table([
    ["", "two-state, ignored", "two-state, enforced", "one-state, ignored", "one-state, enforced"],
    ["row → (1,1,1,0) in <b>Reach</b><sub>r</sub>", "yes", "yes", "no", "no"],
    ["row → (1,1,1,1) in <b>Reach</b><sub>r</sub>", "only from g = 1 rows", "no", "no", "no"],
    ["iso classes of <b>Reach</b><sub>r</sub> (16 objects)", "2", "5", "4", "6"],
    ["core of <b>Act</b><sub>r</sub>", "S<sub>3</sub> action groupoid", "same", "same", "same"],
    ["(1,1,1,g) ≅ (1,1,0,g) in <b>Reach</b><sub>r</sub>", "yes", "only for g = 0", "no", "no"],
], [1.7 * inch] + [(W - 1.7 * inch) / 4] * 4,
    f"Summary of the category models [Lean: {M('thin_core_two_unguarded')}, {M('thin_core_two_guarded')}, "
    f"{M('thin_core_one')}, {M('top_iso_row_unguarded')}, {M('hom_row_top_empty_one')}, {M('hom_row_top_nonempty_two')}, {M('hom_row_topActive_empty_guarded')}, {M('hom_row_topActive_unguarded')}]. The one-state counts include the singleton classes (1,1,1,g)."))
S.append(P("Theorem 6.3 and Proposition 6.5 together locate the difference between the two systems. On the thin categories, which "
           "record only reachability, the two-state system adds nothing up to equivalence unless the precondition is "
           "enforced. On the action categories, which record which composite moves are equal, the constraint N ≥ 1 already "
           "obstructs the inclusion."))

# ============================================================ 7 Clifford
S.append(P("7  Exterior and Clifford structure", "h1"))
S.append(P("The cube {0,1}<super>K</super> is also the basis of the exterior algebra Λ(ℝ<super>K</super>), a deficit set "
           "Z corresponding to the basis vector e<sub>Z</sub>. This section uses that identification to write moves as "
           "linear operators: adding a desideratum to the deficit set, or removing it, becomes, up to sign, a creation or "
           "an annihilation operator, and the invertible bit flip becomes their sum. Those sums generate a Clifford algebra "
           "(Proposition 7.3). The point for this paper is structural: the bit flips, which are reversible symmetries of the "
           "cube, are built from irreversible, nilpotent pieces (Proposition 7.2)."))
S.append(P("Let K be finite and totally ordered (here S &lt; D &lt; H). The exterior algebra Λ(ℝ<super>K</super>) has basis "
           "e<sub>Z</sub>, Z ⊆ K, so its basis is the cube of deficit sets. We write [i = j] for the Kronecker symbol."))
S.append(env("Definition", "7.1", "For i ∈ K let c<sub>i</sub><super>†</super> = e<sub>i</sub> ∧ (·) and c<sub>i</sub> = e<sub>i</sub> ⌋ (·) "
             "(left contraction) on Λ(ℝ<super>K</super>). Put ê<sub>i</sub> = c<sub>i</sub><super>†</super> + c<sub>i</sub>, "
             "ē<sub>i</sub> = c<sub>i</sub><super>†</super> − c<sub>i</sub> and ν<sub>i</sub> = c<sub>i</sub><super>†</super>c<sub>i</sub>. "
             "On blades, e<sub>i</sub> ∧ e<sub>Z</sub> = sgn(i, Z) e<sub>Z∪{i}</sub> if i ∉ Z (else 0) and e<sub>i</sub> ⌋ e<sub>Z</sub> = "
             "sgn(i, Z) e<sub>Z∖{i}</sub> if i ∈ Z (else 0), where sgn(i, Z) = (−1)<super>#{j ∈ Z : j &lt; i}</super>."))
S.append(env("Proposition", "7.2", "(For |K| = 3; (a) holds for every finite K.) (a) {c<sub>i</sub>, c<sub>j</sub>} = {c<sub>i</sub><super>†</super>, c<sub>j</sub><super>†</super>} = 0 and "
             "{c<sub>i</sub>, c<sub>j</sub><super>†</super>} = [i = j], with c<sub>i</sub><super>†</super> the transpose of "
             "c<sub>i</sub> in the blade basis [17]. (b) ê<sub>i</sub> is left Clifford multiplication by e<sub>i</sub>, "
             "ê<sub>i</sub>² = 1, and its support is the bit flip Z ↦ Z △ {i}. (c) The supports of c<sub>i</sub><super>†</super> "
             "and c<sub>i</sub> are the partial maps Z ↦ Z ∪ {i} (i ∉ Z) and Z ↦ Z ∖ {i} (i ∈ Z); these have complementary "
             "domains and complementary images. (d) ν<sub>i</sub> is idempotent and Σ<sub>i</sub>ν<sub>i</sub> acts on e<sub>Z</sub> as "
             "|Z| = N; coordinate permutations (on the subset basis) commute with it.",
             tag=f"Lean: {M('prop72a_CAR')}, {M('prop72a_anticomm_c')}, {M('prop72a_anticomm_cdag')}, {M('prop72a_transpose')}, {M('CARn_ann')}, {M('CARn_cre')}, {M('CARn_mixed')}, "
                 f"{M('prop72b_ehat_eq_Lmul')}, {M('prop72b_ehat_sq')}, {M('prop72b_ehat_support')}, {M('prop72c_domains')}, {M('prop72c_images')}, "
                 f"{M('prop72d_nu_idem')}, {M('prop72d_N')}, {M('prop72d_perm_commute')}; {M('clifford_fermion.py')}, {M('clifford_exact.py')}"))
S.append(P("Read on supports, (b) and (c) say that the invertible move (a flip) is the union of two non-invertible "
           "partial maps with complementary domains and images. In the category Rel, ordered by inclusion of "
           "relations, the flip is the join of the two one-way moves; in Set it is their copairing over "
           "2<super>K</super> = {Z ∌ i} ⊔ {Z ∋ i}. The semigroup model's clr<sub>i</sub> and set<sub>i</sub> are the total idempotent "
           "extensions of these partial maps (identity elsewhere), with set<sub>i</sub> further restricted by the "
           "guard and the requirement that the result lie in Ω<sub>s</sub>. (In deficit terms set<sub>i</sub> removes i from Z; clr<sub>i</sub> adds it.)"))
S.append(eli('fermions and switches', "In chemistry each electron orbital is either empty or occupied, and the Pauli exclusion principle forbids double occupation. Physicists describe this with creation and annihilation operators, c† and c: c† fills an empty orbital and gives zero on a full one, and c empties a full one. Here an 'orbital' is a missing desideratum. The flip that toggles a switch is c† + c: a reversible move built out of two one-way moves."))
S.append(fig("n_matrices", W, "c<sub>S</sub><super>†</super>, c<sub>S</sub> and ê<sub>S</sub> as 8×8 matrices on the blade basis. "
             "For i = S all signs are +1 since S is first in the order; for D and H the signs sgn(i, Z) appear."))
S.append(fig("n_hasse", 4.3 * inch, "The deficit lattice 2<super>K</super> graded by N. ê<sub>S</sub> is the copairing of c<sub>S</sub><super>†</super> "
             "and c<sub>S</sub>. The node with N = 0 is the two-state vertex; the one-state sector is N ≥ 1."))
S.append(env("Proposition", "7.3", "Here Cl(n<sub>+</sub>, n<sub>−</sub>) denotes the Clifford algebra with n<sub>+</sub> generators squaring to +1 and n<sub>−</sub> to −1 "
             "(Lawson and Michelsohn [18] use the opposite sign convention, so our Cl(3,0) is their Cl<sub>0,3</sub>). "
             "(a) ê<sub>i</sub>ê<sub>j</sub> + ê<sub>j</sub>ê<sub>i</sub> = 2[i = j], ē<sub>i</sub>ē<sub>j</sub> + ē<sub>j</sub>ē<sub>i</sub> = −2[i = j] "
             "and ê<sub>i</sub>ē<sub>j</sub> + ē<sub>j</sub>ê<sub>i</sub> = 0, so ê, ē define Cl(3,3) → End(Λℝ<super>3</super>) = "
             "Mat<sub>8</sub>(ℝ); its image has dimension 64, so it is an isomorphism, consistent with Cl(3,3) ≅ Mat<sub>8</sub>(ℝ). "
             "(b) Left multiplication by Cl(3,0) ≅ Mat<sub>2</sub>(ℂ) ≅ ℂ ⊗ ℍ spans an 8-dimensional subspace that contains no "
             "c<sub>i</sub> or c<sub>i</sub><super>†</super>; c<sub>i</sub> = (ê<sub>i</sub> − ē<sub>i</sub>)/2 needs both signatures. "
             "(c) The pseudoscalar ê<sub>K</sub> = ê<sub>1</sub>ê<sub>2</sub>ê<sub>3</sub> is central in Cl(3,0), ê<sub>K</sub>² = −1, and its support is Z ↦ K ∖ Z, "
             "the complement of Proposition 3.4.", tag=f"Lean: {M('prop73a_relations')}, {M('prop73a_cliffordHom_bijective')}, {M('prop73b_cl30Hom_bijective')}, {M('tensorHom_bijective')}, "
                 f"{M('prop73b_range_eq_span')}, {M('prop73b_lmul30_injective')}, {M('prop73b_c_not_mem_range')}, {M('prop73c_pseudo_mem_center')}, "
                 f"{M('prop73c_pseudo_sq')}, {M('lmul30_pseudo')}, {M('prop73c_support')}; {M('clifford_fermion.py')}, {M('clifford2_exact.py')}"))
S.append(P("ê<sub>K</sub> is not central in Cl(3,3): each ē<sub>j</sub> anticommutes with every ê<sub>i</sub> by Proposition 7.3(a), so it anticommutes with the product of three of them, ê<sub>K</sub>ē<sub>j</sub> = −ē<sub>j</sub>ê<sub>K</sub>."))
S.append(env("Proposition", "7.4", "The partition of 2<super>K</super> by N = |Z| matches the ℤ-grading of the algebra Λ(ℝ<super>K</super>) and, "
             "through the vector-space isomorphism Λ(ℝ<super>K</super>) ≅ Cl(3,0), a decomposition of Cl(3,0) that is not an "
             "algebra grading (Cl(3,0) is only ℤ/2-graded and ℤ-filtered). Neither ∪ nor △ is additive in N; △ preserves "
             "N mod 2. For finite-dimensional quadratic spaces Cl(V<sub>1</sub> ⊕ V<sub>2</sub>) ≅ Cl(V<sub>1</sub>) ⊗̂ Cl(V<sub>2</sub>) as ℤ/2-graded algebras "
             "[18, Ch. I, Sec. 1], and with zero form Λ(V<sub>1</sub> ⊕ V<sub>2</sub>) ≅ ΛV<sub>1</sub> ⊗̂ ΛV<sub>2</sub>. This is the algebraic shadow of Proposition 2.10: "
             "the exterior face ring Λ[Φ] = Λ/I<sub>Φ</sub> of a simplicial complex Φ, where I<sub>Φ</sub> = (e<sub>Z</sub> : Z ∉ Φ) is the ideal of non-faces, satisfies "
             "Λ[F<sub>σ</sub> ∗ F<sub>σ′</sub>] ≅ Λ[F<sub>σ</sub>] ⊗̂ Λ[F<sub>σ′</sub>], because the non-faces of the join are the Z ⊔ Z′ with "
             "Z ∉ F<sub>σ</sub> or Z′ ∉ F<sub>σ′</sub>, so the ideal corresponds to I<sub>F<sub>σ</sub></sub> ⊗̂ Λ + Λ ⊗̂ I<sub>F<sub>σ′</sub></sub> (each ideal is "
             "spanned by its non-face blades, since non-faces are up-closed)."))

S.append(proof('The graded tensor isomorphisms are [18, Ch. I, Sec. 1]. |Z △ Z′| ≡ |Z| + |Z′| (mod 2). A blade e<sub>Z⊔Z′</sub> is a non-face of the join iff Z or Z′ is a non-face, and non-faces are closed upwards, so each ideal is spanned by its non-face blades and the ideals correspond as stated.'))
S.append(env("Proposition", "7.5", "(Signature.) On the real span of the c<sub>i</sub> and c<sub>i</sub>† (i ∈ K), the anticommutator gives a "
             "symmetric bilinear form (T, T′) ↦ ½{T, T′}, scalar-valued by Proposition 7.2(a): ½{c<sub>i</sub>, c<sub>j</sub>†} = ½[i = j] and "
             "½{c<sub>i</sub>, c<sub>j</sub>} = ½{c<sub>i</sub>†, c<sub>j</sub>†} = 0. The six operators are linearly independent (their supports are "
             "disjoint), so this is the nondegenerate split (hyperbolic) form on a 6-dimensional space. The ê<sub>i</sub> and ē<sub>i</sub> are an "
             "orthogonal basis for it with ê<sub>i</sub>² = 1 and ē<sub>i</sub>² = −1, so by Sylvester's law of inertia every orthogonal basis "
             "has three vectors of each sign; this is why the algebra they generate is Cl(3,3) (Proposition 7.3(a)). The identity "
             "component Spin<super>+</super>(3,3) is isomorphic to SL(4,ℝ) (the Klein correspondence: SL(4,ℝ) acts on Λ<super>2</super>ℝ<super>4</super> "
             "preserving the pairing Λ<super>2</super> × Λ<super>2</super> → Λ<super>4</super> ≅ ℝ, which has signature (3,3); the kernel is ±1, the image "
             "is the identity component SO<super>+</super>(3,3) by connectedness and dimension 15, and on the maximal compact subgroups "
             "SO(4) = (SU(2) × SU(2))/±1 → SO(3) × SO(3) the cover is nontrivial on each factor, which singles out the spin cover). It acts on Λ(ℝ<super>K</super>) = Λ<super>even</super> ⊕ Λ<super>odd</super> (4 + 4) through its two half-spin "
             "representations; we do not use this.", tag=f"Lean (the form): {M('rem75_six_linIndep')}, {M('rem75_scalar')}, {M('rem75_gram_c')}, {M('rem75_signature')}, {M('rem75_nondegenerate')}; "
                 f"Computation: {M('inertia_exact.py')} and {M('inertia_check.py')} check only that SL(4,ℝ) preserves the wedge pairing and that it has signature (3,3); the isomorphism is standard and not checked here"))

# ============================================================ 8 games
S.append(proof("The form and its Gram matrix are computed in the statement; Sylvester's law of inertia gives the signature. The isomorphism with SL(4,ℝ) is the standard Klein correspondence sketched in parentheses, which we do not use."))
S.append(P("8  Two games", "h1"))
S.append(P("In the poster the desiderata are political goals. In this section they are solution concepts of a game, as "
           "in Definition 2.3: 'efficient' (the best symmetric equilibrium) and 'safe' (maximin), and a game is a strategic "
           "dilemma when no strategy is both. We treat the two further posters of the introduction, show that both games "
           "are dilemmas, and show that the weakest-link game, although it has three strategies, is not a trilemma."))
S.append(env("Definition", "8.1", "(Weakest-link game [19].) Fix m ≥ 2 players and strategies L = {Hare &lt; Boar &lt; Stag}, "
             "identified with {1, 2, 3}. At a profile a = (a<sub>1</sub>, …, a<sub>m</sub>) ∈ L<super>m</super> player i receives "
             "u<sub>i</sub>(a) = 3·min<sub>j</sub> a<sub>j</sub> − 2a<sub>i</sub> + 1. The solution concept is pure Nash equilibrium. For m = 2 the row "
             "player's payoffs are given in Table 4.", tag=f"Lean: {M('pay')}, {M('T')}, {M('table')}"))
S.append(table([
    ["row \\ column", "Hare", "Boar", "Stag"],
    ["Hare", "2", "2", "2"], ["Boar", "0", "3", "3"], ["Stag", "−2", "1", "4"]],
    [1.1 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch], "Weakest-link payoffs, m = 2 (row player)."))
S.append(fig("1_payoff_landscape", W, "The payoff table of Table 4 drawn as bars and as a heatmap; boxed: the three pure Nash "
             "equilibria. There are also mixed equilibria, for example the pairwise ⅔ mixtures."))
S.append(eli('the weakest link', 'In a team project the slowest member often sets the pace. Here each player picks an effort level, and everyone is paid by the lowest effort chosen, minus the cost of their own effort. Choosing high effort is only worthwhile if you trust everyone else to match it. Laboratory experiments with this game (Van Huyck, Battalio and Beil) found that large groups tend to slide towards the lowest effort.'))
S.append(env("Definition", "8.2", "(Conformity game.) The symmetric 2×2 game on {Dissent, Conform} with row payoffs "
             "u(Dissent, Dissent) = 4, u(Dissent, Conform) = −3, u(Conform, Dissent) = 2, u(Conform, Conform) = 1.",
             tag=f"Lean: {M('uConf')}, {M('Dilemma.U')}"))
S.append(env("Proposition", "8.3", "(a) The conformity game is a strategic dilemma: σ<sub>u</sub>(Dissent) = {eff} and σ<sub>u</sub>(Conform) = {safe}. "
             "(b) The two-player weakest-link game is a strategic dilemma: σ<sub>u</sub>(Stag) = {eff}, σ<sub>u</sub>(Hare) = {safe} (by hand), σ<sub>u</sub>(Boar) = ∅. "
             "(c) Its pure Nash equilibria are exactly the diagonal profiles; Hare's payoff is constant (2); "
             "(L, min) is a commutative idempotent monoid with unit Stag and absorbing element Hare. (d) The conformity "
             "game is not a weakest-link game (a conformer's payoff depends on the partner), and is not equal, even up to "
             "positive affine transformation, to the {Hare, Stag} restriction (positive affine maps preserve the constancy of Hare's payoff, and neither strategy here has constant payoff: 2 ≠ 1 (Lean) and 4 ≠ −3 (by hand)). (e) With K′ = {¬eff, ¬safe, eff ∨ safe}, which is invariant under positive affine changes of payoff, the two-player weakest-link game is a 3-lemma: σ(Hare) = {¬eff, eff ∨ safe}, σ(Boar) = {¬eff, ¬safe}, σ(Stag) = {¬safe, eff ∨ safe}.",
             tag=f"Lean: {M('conformity_is_dilemma')}, {M('conformity_roles')}, {M('weakest_link_is_dilemma')}, "
                 f"{M('boar_satisfies_neither')}, {M('pureNE_iff')}, {M('hare_constant')}, {M('min_band')}, "
                 f"{M('not_weakest_link')}; (e): from (b)"))
S.append(P("Proposition 8.3(b) shows that three strategies do not make a trilemma: with K = {eff, safe} the weakest-link "
           "game is a 2-lemma, and Boar satisfies neither desideratum."))
S.append(env("Proposition", "8.4", "Let m ≥ 2 and k ∈ {1, 2}, and suppose all players are at level k. Suppose each of the other "
             "m − 1 players plays k or k + 1 under some joint distribution, and let χ be the probability that all of them "
             "play k + 1. Staying pays k + 1; moving to k + 1 pays k + 2 with probability χ and k − 1 otherwise. Hence "
             "moving up is strictly better iff χ &gt; ⅔.", tag=f"Lean: {M('climb_payoffs')}, {M('climb_threshold')}"))
S.append(env("Corollary", "8.5", "If the other players move up independently, each with probability p, then χ = p<super>m−1</super> "
             "and moving up is strictly better iff p &gt; p*<sub>m</sub> = (⅔)<super>1/(m−1)</super>.",
             tag=f"Lean: {M('n_player')} (arithmetic step); {M('check_games.py')} derives the expectation for m ≤ 7"))
S.append(env("Remark", "8.6", "Independence is what produces the exponent: perfectly correlated partners give χ = p and the "
             "threshold ⅔ for every m. Associativity of min only makes the m-player payoff well defined. For the "
             "conformity game Proposition 2.11 gives the threshold (1 − (−3))/((4 − 2) + (1 − (−3))) = ⅔ on the "
             "probability that the partner dissents (Lean: " + M("conformity_threshold") + ")."))
S.append(eli('why big teams need more trust', "If each of your m − 1 partners independently matches your step up with probability p, all of them do so with probability p<super>m−1</super>, which shrinks fast as the team grows. To keep that above ⅔, each partner must be more reliable the larger the team: 82% for three players and 98% for twenty. This is the arithmetic behind 'a chain is only as strong as its weakest link'. It assumes the partners act independently; partners who coordinate change the answer."))
S.append(fig("2_strategy_simplex", W, "Left: population mean payoff under random pairwise matching with the payoffs of Table 4, as a function of the "
             "population mix, with exact minimum 4/3 at (⅔ Hare, 0, ⅓ Stag) (KKT computation in " + M("check_games.py") + "). Right: replicator dynamics; on a grid "
             "estimate, 53%, 34% and 13% of the simplex flow to all-Hare, all-Boar and all-Stag [Computation, for the grid: " + M("games_arb.py") + " (validated integration); "
             "the true basin areas are only bracketed, Hare 51.2–54.7%, Boar 32.3–35.8%, Stag 13.0–16.4%: " + M("basins_cells_arb.py") + "]."))
S.append(KeepTogether([Table([[Image(f"{FIG}/3_dilemma_expected_utility.png", width=W / 2 - 4, height=(W / 2 - 4) * 0.53),
                               Image(f"{FIG}/4_trust_threshold.png", width=W / 2 - 4, height=(W / 2 - 4) * 0.51)]],
                             colWidths=[W / 2, W / 2]),
                       P(f"<b>Figure {FIGN[0] + 1}.</b> Left: conformity game; against a partner who dissents with probability q, "
                         "Dissent pays 7q − 3 and Conform pays q + 1 in expectation, crossing at q = ⅔. Right: p*<sub>m</sub> = (⅔)<super>1/(m−1)</super> under independence.", "cap")]))
FIGN[0] += 1

# ============================================================ 9 conclusions
S.append(P("9  Conclusions and further work", "h1"))
S.append(P("Definition 2.2 makes 'n-lemma' a property of a satisfaction map: the achievable family is the boundary of a "
           "simplex. For the one-state trilemma, the poster's yes/no claims are inputs to every model we built, and "
           "Propositions 2.8 and 5.5 merely confirm that the encodings reproduce them. What the models add is the "
           "following. Within the hyperoctahedral group the symmetry group is S<sub>3</sub>, and continuous groups enter only through an extra encoding "
           "(Section 3). The binary table hides a choice between inequivalent readings of partial satisfaction "
           "(Proposition 4.2). In the total-map encoding the order of resolution matters, and the advantage of meeting "
           "the precondition first has an exact form (Propositions 5.6 and 5.9). On reachability, the two-state system "
           "differs from the one-state system only through the precondition, but on composite moves the constraint N ≥ 1 already "
           "separates them (Theorem 6.3 and Proposition 6.5). Transport of the deficit is the invertible core, the S<sub>3</sub> "
           "action groupoid. Resolution is a set<sub>i</sub> step: it is not invertible, and it lowers N by 1 exactly "
           "when v<sub>i</sub> = 0 and set<sub>i</sub> is not blocked."))
S.append(P("Open questions.", "h2"))
S += li([

    "<b>Q1.</b> View finite symmetric games as closed open games [20]. Is there a symmetric monoidal category [21] of "
    "triples (X, K, σ), with the tensor product of Definition 2.9, through which (A, u) ↦ (A, {eff, safe}, σ<sub>u</sub>) is "
    "functorial? Equality with the tensor product is impossible, since a game's triple has |K| = 2 and a tensor product of two "
    "has |K| = 4; for symmetric two-player games (A, u), (A′, u′), take the product (A × A′, u ⊕ u′), played componentwise with payoffs added, which is again a symmetric two-player game; the question is whether this product is related to the tensor product by a comparison "
    "map along the codiagonal {eff, safe} ⊔ {eff, safe} → {eff, safe} (a lax monoidal structure), and if not, which of eff and safe fails.",
    "<b>Q2.</b> Proposition 2.8 says that resolution changes the data. Which notion of morphism between triples (X, K, σ) "
    "(for example, maps of X compatible with σ, or refinements of K) makes 'resolution' a universal construction, such as "
    "a free completion adding a top element to σ(X)?",
    "<b>Q3.</b> Without convexity Theorem 2.16 has no analogue (Example 2.17). Which conditions "
    "between convexity and none restore a bound in terms of dim E, for example a bound on the number of convex pieces of "
    "every intersection of acceptance sets? Topological versions of Helly's theorem [10] are the natural starting point.",
])

# ============================================================ references
S.append(P("References", "h1"))
for r in [
    "[1] B. Ganter and R. Wille, <i>Formal Concept Analysis: Mathematical Foundations</i>. Berlin, Germany: Springer, 1999, doi: 10.1007/978-3-642-59830-2.",
    "[2] M. Barr, <i>*-Autonomous Categories</i> (Lecture Notes in Mathematics, vol. 752). Berlin, Germany: Springer, 1979, doi: 10.1007/BFb0064579.",
    "[3] B. Eckmann, “Harmonische Funktionen und Randwertaufgaben in einem Komplex,” <i>Comment. Math. Helv.</i>, vol. 17, no. 1, pp. 240–255, 1944, doi: 10.1007/BF02566245.",
    "[4] S. Krishnagopal and G. Bianconi, “Spectral detection of simplicial communities via Hodge Laplacians,” <i>Phys. Rev. E</i>, vol. 104, no. 6, Art. no. 064303, 2021, doi: 10.1103/PhysRevE.104.064303.",
    "[5] S. Krishnagopal and G. Bianconi, “Topology and dynamics of higher-order multiplex networks,” <i>Chaos Solitons Fractals</i>, vol. 177, Art. no. 114296, 2023, doi: 10.1016/j.chaos.2023.114296.",
    "[6] M. Papillon et al., “Beyond Euclid: An illustrated guide to modern machine learning with geometric, topological, and algebraic structures,” <i>Mach. Learn.: Sci. Technol.</i>, vol. 6, no. 3, Art. no. 031002, 2025, doi: 10.1088/2632-2153/adf375.",
    "[7] F. Battiston, G. Cencetti, I. Iacopini, V. Latora, M. Lucas, A. Patania, J.-G. Young, and G. Petri, “Networks beyond pairwise interactions: Structure and dynamics,” <i>Phys. Rep.</i>, vol. 874, pp. 1–92, 2020, doi: 10.1016/j.physrep.2020.05.004.",
    "[8] C. Bick, E. Gross, H. A. Harrington, and M. T. Schaub, “What are higher-order networks?,” <i>SIAM Rev.</i>, vol. 65, no. 3, pp. 686–731, 2023, doi: 10.1137/21M1414024.",
    "[9] G. Toulouse, “Theory of the frustration effect in spin glasses: I,” in <i>Spin Glass Theory and Beyond</i>, M. Mézard, G. Parisi, and M. A. Virasoro, Eds. (World Scientific Lecture Notes in Physics, vol. 9). Singapore: World Scientific, 1987, pp. 99–103, doi: 10.1142/9789812799371_0009. Reprinted from <i>Commun. Phys.</i>, vol. 2, p. 115, 1977.",
    "[10] L. Danzer, B. Grünbaum, and V. Klee, “Helly's theorem and its relatives,” in <i>Convexity</i> (Proc. Symp. Pure Math., vol. 7). Providence, RI, USA: Amer. Math. Soc., 1963, pp. 101–180, doi: 10.1090/pspum/007/0157289.",
    "[11] F. Kirwan, “Convexity properties of the moment mapping, III,” <i>Invent. Math.</i>, vol. 77, no. 3, pp. 547–552, 1984, doi: 10.1007/BF01388838.",
    "[12] H. Sati and U. Schreiber, “The quantum monadology,” <i>Quantum Stud.: Math. Found.</i>, vol. 12, no. 3, Art. no. 25, 2025, doi: 10.1007/s40509-025-00368-5.",
    "[13] J. C. Baez, “The octonions,” <i>Bull. Amer. Math. Soc. (N.S.)</i>, vol. 39, no. 2, pp. 145–205, 2002, doi: 10.1090/S0273-0979-01-00934-X.",
    "[14] J. Tooby-Smith, “HepLean: Digitalising high energy physics,” <i>Comput. Phys. Commun.</i>, vol. 308, Art. no. 109457, 2025, doi: 10.1016/j.cpc.2024.109457.",
    "[15] J. M. Howie, <i>Fundamentals of Semigroup Theory</i> (London Mathematical Society Monographs, New Series, vol. 12). Oxford, U.K.: Clarendon Press, 1995.",
    "[16] S. Mac Lane, <i>Categories for the Working Mathematician</i>, 2nd ed. (Graduate Texts in Mathematics, vol. 5). New York, NY, USA: Springer, 1998, doi: 10.1007/978-1-4757-4721-8.",
    "[17] P. Jordan and E. Wigner, “Über das Paulische Äquivalenzverbot,” <i>Z. Phys.</i>, vol. 47, pp. 631–651, 1928, doi: 10.1007/BF01331938.",
    "[18] H. B. Lawson, Jr. and M.-L. Michelsohn, <i>Spin Geometry</i> (Princeton Mathematical Series, vol. 38). Princeton, NJ, USA: Princeton Univ. Press, 1989.",
    "[19] J. B. Van Huyck, R. C. Battalio, and R. O. Beil, “Tacit coordination games, strategic uncertainty, and coordination failure,” <i>Amer. Econ. Rev.</i>, vol. 80, no. 1, pp. 234–248, 1990.",
    "[20] N. Ghani, J. Hedges, V. Winschel, and P. Zahn, “Compositional game theory,” in <i>Proc. 33rd Annu. ACM/IEEE Symp. Logic in Computer Science (LICS)</i>, Oxford, U.K., 2018, pp. 472–481, doi: 10.1145/3209108.3209165.",
    "[21] J. C. Baez and M. Stay, “Physics, topology, logic and computation: A Rosetta Stone,” in <i>New Structures for Physics</i>, B. Coecke, Ed. (Lecture Notes in Physics, vol. 813). Berlin, Germany: Springer, 2010, pp. 95–172, doi: 10.1007/978-3-642-12821-9_2.",
    "[22] L. de Moura and S. Ullrich, “The Lean 4 theorem prover and programming language,” in <i>Automated Deduction – CADE 28</i> (Lecture Notes in Computer Science, vol. 12699). Cham, Switzerland: Springer, 2021, pp. 625–635, doi: 10.1007/978-3-030-79876-5_37.",
    "[23] The mathlib Community, “The Lean mathematical library,” in <i>Proc. 9th ACM SIGPLAN Int. Conf. Certified Programs and Proofs (CPP)</i>, New Orleans, LA, USA, 2020, pp. 367–381, doi: 10.1145/3372885.3373824.",
    "[24] H. Georgi, <i>Lie Algebras in Particle Physics: From Isospin to Unified Theories</i>, 2nd ed. Boca Raton, FL, USA: CRC Press, 2018 (reissue of the 1999 edition), doi: 10.1201/9780429499210.",
    "[25] A. Geroldinger and F. Halter-Koch, <i>Non-Unique Factorizations: Algebraic, Combinatorial and Analytic Theory</i>. Boca Raton, FL, USA: Chapman and Hall/CRC, 2006, doi: 10.1201/9781420003208.",
    "[26] D. Adams, <i>The Hitchhiker's Guide to the Galaxy</i>. London, U.K.: Pan Books, 1979.",
]:
    S.append(P(r, "ref"))

# ============================================================ Appendix A
S.append(CondPageBreak(3 * inch))
S.append(P("Appendix A  Formalisation and computation", "h1"))
S.append(P("Protocol: Lean 4 (v4.35.0) with Mathlib [22], [23], and for LorentzCover.lean and the physlean/ bridge files the Physlib library (PhysLean, formerly HepLean) [14]; "
           "no sorry, no native_decide, no added axioms; finite counts are proved by certificates checked in the kernel with decide, "
           "and each soundness theorem turns the certificate into a statement about the monoid itself (Nat.card of the submonoid closure, of its idempotents, "
           "of its J-quotient). Every "
           "listed theorem has #print axioms contained in {propext, Classical.choice, Quot.sound} (some use fewer); definitions "
           "(Achievable, IsNLemmaOf, Safe, tensor, encode, σGame, Gen, step, Th, pay, T, uConf, Dilemma.U, N_res_functor, N_sac_functor) are cited for reference. "
           "Independent Python checks use exhaustive enumeration or sympy. Lean indices are 0-based: Lean "
           f"{M('Fin 3')} index i is the text's coordinate i + 1, and {M('t01')}, {M('t12')} are the transpositions (12), (23). "
           f"Lean writes {M('P')} for pre and {M('Pset')}, {M('Qset')} for <b>C</b>, <b>U</b>. Paths are relative to the working folder."))
S.extend(table([
    ["File", "Contents (cited declarations)", "Result"],
    ["defs/NLemma.lean", "Achievable, IsNLemma, IsNLemmaOf; isNLemma_iff_family, isNLemma_iff_coatoms, under_coatom, coatom_attained, "
     "deficit_nonempty, deficit_eq_singleton, resolved_of_top, poster_card, poster_trilemma, two_state_resolves, conformity_is_dilemma, "
     "conformity_roles, weakest_link_is_dilemma, boar_satisfies_neither, threshold, conformity_threshold, tensor, tensor_achievable, tensor_not_nlemma",
     "18 theorems, all printed"],
    ["semigroup/Trilemma.lean", "step_feas, one_state_unreachable, two_state_reachable, guard_only_P, set_inert_before_P, reaching_word_contains_P, "
     "commutation_table, P_set_commute_iff, injective_word_is_perm_word, units_eq_S3, S3_realised, act_faithful", "25 theorems; 13 printed"],
    ["category/Binary.lean", "reach_iff, thin_core_*, top_iso_row_unguarded, hom_row_top_empty_one, hom_row_top_nonempty_two, hom_row_topActive_unguarded, hom_row_topActive_empty_guarded, word_invertible_iff, act_faithful, N_not_functorial, "
     "N_res_functor, N_sac_functor (definitions), sacrifice_not_invariant, incl_reflects, gc_left, gc_right_unguarded, incl_essSurj_unguarded "
     "(instance), no_right_adjoint_guarded, incl_not_essSurj_guarded, P_reflector, factor_through_P, P_idempotent_not_id", "56 theorems; 27 printed"],
    ["category/Partial.lean", "P_down, Q_down, bary_not_in_Q, join_iff, P_maximal_iff, bary_maximal, Q_maximal_iff, join_P_not_Q, Q_not_convex, rows_no_upper_bound, P_no_top", "18 theorems; 14 printed"],
    ["games/Games.lean", "table, pureNE_iff (m = 2), hare_constant, min_band, climb_payoffs, climb_threshold, n_player (arithmetic only), "
     "dissent_threshold, not_weakest_link, conform_risk_dominant", "10 theorems, all printed"],
    ["su3/SU3Closure.lean", "rhoPlus8_not_psd, rank_one_diag, rank_one_trace, weyl_permutes_diag (Propositions 3.8, 3.9)", "4 theorems, all printed"],
    ["su3/Inertia.lean", "encode, encode_posSemidef, encode_rank, congr_rank, congr_posSemidef, N_congr_invariant, no_congr_to_zero, "
     "herm2_det, diag_congr_entry, diag_congr_apply (Propositions 3.12, 3.13; closures over ℂ)", "9 theorems, all printed"],
    ["semigroup/Symmetry.lean", "G3 (B<sub>3</sub> as a group), card_G3, toSym_injective, isIso_iff_mem_range, card_isometries, stab_R_iff, stab_N_iff, stab_NGE1_iff, "
     "mem_stabSub_iff_stab, stabSub_equiv_S3, card_resolvers, resolver_wt_one, card_stabRPerm (Definition 3.2, Proposition 3.3)", "33 theorems; 20 printed"],
    ["su3/LinAlg.lean", "mu_image_sphereC, muR_image_sphereR, mu_eq_iff, muR_eq_iff, muP_range, muP_torus_invariant, one_sub_bijOn_face, "
     "no_equivariant_action_SO3/SU3, SO3_orbit_e1_meets_simplex, closure_props, unitary_conj_charpoly, SU3_moves_born_weights, weyl_in_SU3_paper, "
     "SU3_fixed_state_iff, closure_trace (Propositions 3.5, 3.8)", "39 theorems; 30 printed"],
    ["su3/LinAlg2.lean", "psd_cong_iff_rank, psd_cong_normal_form, dcong_born, dcong_born_zero_iff, face_transitive, herm2_exists_unique, "
     "herm2_posSemidef_iff, herm2_rank_one_iff, dilemma_light_cone, SL2_cong, boost_action, boost_log_odds, stochastic_inv_nonneg_perm, "
     "exp_neg_generator_has_neg_entry, exp_generator_stochastic, exp_generator_semigroup, exp_generator_no_stochastic_inverse, "
     "herm2_trace, bloch_ball, bloch_sphere, bloch_north, bloch_south, bloch_centre, apex_of_trace_zero, boost_mulVec, boost_fixes_poles, "
     "boost_dilation (Propositions 3.12, 3.13, 3.14, Lemma 4.4; any finite size)", "50 theorems; 46 printed"],
    ["su3/LorentzCover.lean", "paper_double_cover, congr_herm2, SL2C_double_cover, image_proper_orthochronous (Proposition 3.13(b), "
     "with Physlib's toRestrictedLorentzGroup, transported to the coordinates ζ)", "10 theorems; 9 printed"],
    ["physlean/BridgeLightCone.lean", "H_eq_sum_pauliMatrix, pauliBasis_repr_H, H_det, H_posSemidef_iff_causallyFollows, H_posDef_iff_interiorFutureLightCone, "
     "H_null_iff_futureLightConeBoundary, bloch_ball_spatialPart, paperBoost_eq_SL2C_boostAxis, boost_convention (Propositions 3.13(a),(c) and 3.14 "
     "against Physlib's Pauli basis, Minkowski product and causal cones)", "19 theorems; 16 printed"],
    ["physlean/BridgeGellMann.lean", "physlean_gellMann_eq_paper, paperL_trace_mul, prop39_physlean_lambda8, rhoPlus8_not_psd_C (Proposition 3.9: "
     "the Gell-Mann matrices equal Physlib's under a relabelling, with the same normalisation)", "8 theorems; 6 printed"],
    ["physlean/BridgeClifford.lean", "Q30_eq_physlean_form, physlean_ofCliffordAlgebra_eq_paper, cl30Hom_surjective, cl30Hom_injective "
     "(Proposition 7.3(b): Cl(3,0) ≅ M<sub>2</sub>(ℂ) is Physlib's ofCliffordAlgebra, same sign convention)", "11 theorems; 6 printed"],
    ["physlean/BridgeQuantumInfo.lean", "qubit_MState_iff_bloch_ball, pure_normalize_eq_closure_state, uniform_eq_third, prop39_states "
     "(Propositions 3.8, 3.9, 3.14 against Physlib's QuantumInfo density matrices)", "4 theorems; 4 printed"],
    ["falsify/sage/ (6 scripts)", "SageMath 10.10 + GAP as a second implementation: B<sub>3</sub> and the stabilisers, SU(3) products and singlets (N ≤ 5), Dav(ℤ/N) for N ≤ 30, hollow-simplex homology for n ≤ 10, the monoid orders, idempotents and J-classes of Table 2, the 87 clashes, Cl(3,0) and Cl(3,3) (exact)", "PASS 501 / FAIL 0"],
    ["falsify/hypothesis/", "Hypothesis property tests: Section 2 (Definition 2.1 to Theorem 2.16), Appendix C, Lemma 4.4, and Appendix Oy under the full generation axiom (Res may shrink or leave Obj); no counterexample (numerical)", "PASS 35 / FAIL 0"],
    ["falsify/z3/ (5 scripts)", "Z3, each claim negated and refuted on a named finite bound: Section 2 (Lemma 2.5 to Example 2.17; Theorem 2.16(a) for d = 1, n ≤ 6 and d = 2, n ≤ 5), Section 8, Appendix C (Proposition C.3(b), D(ℤ/N) = N for N ≤ 7), Appendix Oy; no countermodel found", "PASS 2292 / FAIL 0"],
    ["falsify/cadabra/ (3 scripts)", "Cadabra 2.6.1 tensor algebra: the sign rule of Definition 7.1 (|K| = 3, 4), the S<sub>3</sub> action on ΛC<super>3</super> (Proposition 3.4), CAR and the Clifford relations, Γ<sub>123</sub><super>2</super> = −1 and its centrality (Propositions 7.2, 7.3), the Klein quadric (Proposition 7.5), and the Levi-Civita identities of Appendix C (Propositions C.2, C.4, C.5) (exact)", "PASS 717 / FAIL 0"],
    ["falsify/pint/ (2 scripts)", "Pint 0.26.2 dimensional analysis with exact rational unit conversions: det G as (mc<super>2</super>)<super>2</super> and as the interval c<super>2</super>t<super>2</super> − |x|<super>2</super>, SL(2,ℂ) action, boosts and rapidity (Propositions 3.9, 3.12(b), 3.13–3.15, Appendix A); the rate equations of Lemma 4.4, Definition 5.7 and Propositions 5.8–5.10 with rates and times in mixed units; transcendental values in Arb", "PASS 620 / FAIL 0"],
    ["physlean/physlean_check.py", "the bridged identities re-derived with sympy; cone and Bloch-ball equivalences on 9<super>4</super> and 7<super>3</super> rational grids", "PASS 32 / FAIL 0"],
    ["su3/StochUnits.lean", "isUnit_iff_perm, unitsEquiv, unitsEquivS3, card_units_S3 (Lemma 4.4, unit group)", "11 theorems; 8 printed"],
    ["semigroup/MonoidCertCore.lean, MonoidCounts_*.lean", "for each regime r: card_M, card_idempotents, card_Jclasses, minimal_ideal, "
     "minimal_ideal_single_J, card_MP, MPk_iso (the Option encoding is a monoid isomorphism from the partial maps) (Table 2), "
     "by kernel-checked certificates generated by gen_certificates.py", "MonoidCertCore: 79 theorems, none printed; MonoidCounts_*: 127/103/103/103 theorems, 14 printed in each (8 regime theorems and Kset_J, Kset_Jclass, card_MPk_eq, MPk_equiv, genMapP_eq, PMap.toEnd_injective)"],
    ["semigroup/Flows.lean", "thetaP/yR solutions and P_unique, R_unique, PR_of_solutions, RP_of_solutions, delta_formula, delta_nonneg, "
     "delta_eq_zero_iff, delta_isBigO, delta_second_order_bound, lieBracket_P_R, lieBracket_P_Rfree, modelI_ratio_const′, "
     "modelI_share_const′, modelI_fixed (Propositions 5.8(a), (c), 5.9)", "40 theorems; 27 printed"],
    ["semigroup/FlowsModelII.lean", "projCone_min, projT_min, tcone_iff_feasible, exists_first_hit, Ysol_isSol, IsSol.eq_Ysol, IsSol.S_antitone, IsSol.hitting, IsSol.shares_before, "
     "IsSol.stays_on_face, IsSol.after, IsSol.shares_tendsto, IsSol.mem_box, IsSol.fixed (Proposition 5.8(b), (c))", "38 theorems; 28 printed"],
    ["category/Clash.lean, ClashCount.lean", "eq_one_state, ne_two_state, no_gen_functor, no_hom; card_MP_Ign, card_MP_Enf, card_E_Ign, "
     "card_E_Enf, card_E_sub_card_MP (Proposition 6.5 and the count 87)", "94 theorems; 12 printed"],
    ["games/Clifford.lean, Clifford2.lean", "prop72*, CARn_* (any finite K), prop73a_relations, prop73c_support, prop73b_lmul30_injective, prop73c_pseudo_sq, lmul30_pseudo, prop73a_cliffordHom_bijective (Cl(3,3) ≅ Mat<sub>8</sub>(ℝ)), "
     "prop73b_cl30Hom_bijective (Cl(3,0) ≅ Mat<sub>2</sub>(ℂ)), tensorHom_bijective (≅ ℂ ⊗ ℍ), prop73b_range_eq_span, prop73b_c_not_mem_range, "
     "prop73c_pseudo_mem_center, rem75_* (Propositions 7.2, 7.3, Proposition 7.5)", "128 theorems; 63 printed"],
    ["defs/Agents.lean", "achievable_of_ne_univ, achievable_of_card_lt, lower_order_blind, ringσ, ringSol_spec, ring_achievable_univ_iff, "
     "ring_isNLemma_iff, ring_isNLemmaOf, achievable_iff_nerve, helly_nlemma_bound (via Mathlib's Convex.helly_theorem′), halfσ, halfσ_convex, "
     "finrank_halfspace, halfσ_isNLemmaOf (Propositions 2.12, 2.13, Lemma 2.15, Theorem 2.16)", "16 theorems; 12 printed"],
    ["su3/Colour.lean", "scalar_mem_SU, no_singlet, det_singlet, det_singlet_ne_zero, Neutral, CritFeasible, critFeasible_classify, critFeasible_card_le, "
     "critFeasible_pair, critFeasible_const, braid, third, exch_eigen_eq, exch_pairwise_all, exch_not_nlemma, det_closure, det_diag_carrier_ne_zero_iff "
     "(Appendix C: Propositions C.2–C.5; N<sub>c</sub> is N in Lean)", "19 theorems; 15 printed"],
    ["oy/Oy.lean", "State, Exh, Generates, consensusCount (definitions; consensusCount s t = #{u &lt; t : Con<sub>u</sub>}; objections are natural numbers; agents are not modelled; the text's m is n in card_gt), not_exh_succ, card_step, card_ge, card_gt, no_eschaton, CritFeasible, minyan (Appendix Oy: Definition Oy.1, Proposition Oy.2, Corollary Oy.3, Proposition Oy.5)", "6 theorems, all printed"],
    ["Hodge.lean", "ker_L1hollow, finrank_ker_L1hollow, ker_L1full (the paragraph after Lemma 2.5, n = 3, over ℚ)", "9 theorems, all printed"],
    ["semigroup/binary_check.py", "monoid closure, J-classes, units of partial maps, words of length ≤ 6 (4,185,097 pairs)", "PASS 51 / FAIL 0"],
    ["semigroup/continuous_check.py", "first integrals and limits by floating-point Euler integration; ordering advantage and bracket (sympy)", "numerical; PASS 46 / FAIL 0"],
    ["category/check_category.py", "hom-sets, cores, adjunction conditions, the 87 clashes", "PASS 2975 / FAIL 0"],
    ["category/clash.py", "Proposition 6.5: the example clr<sub>1</sub>;set<sub>1</sub>;set<sub>2</sub> = set<sub>1</sub>;set<sub>2</sub>;clr<sub>3</sub>, one-state yes, two-state no, both guard settings (exact)", "PASS 5 / FAIL 0"],
    ["category/gen_clash_cert.py", "Proposition 6.5: |Pair<sub>γ</sub>| − |M̃<sub>(1,γ)</sub><super>⊥</super>| = 87 and the orders 381, 391; regenerates ClashCount.lean and checks it is unchanged", "PASS 5 / FAIL 0"],
    ["category/clash_split.py", "the 87 excess elements after Proposition 6.5: 15 over the empty partial map, 72 over nonempty maps (exact)", "PASS 7 / FAIL 0"],
    ["su3/su3_closure.py", "Herm(2) vs Herm(3) determinants, the +λ<sub>8</sub> non-state, rank-one weights, U(ℓ) invariance, SU(3) spectra, Weyl S<sub>3</sub>, I/3, purity", "PASS 21 / FAIL 0"],
    ["su3/inertia_check.py", "inertia of diagonal closures and its congruence invariance, rank strata, positive diagonal "
     "action on faces, light cone, SL(2,ℂ), boosts and log-odds, Herm(3) cubic, signature (3,3), Klein correspondence (wedge pairing)", "PASS 1846 / FAIL 0"],
    ["defs/agents_check.py", "Proposition 2.13 for n ≤ 7 and all twists; blindness and the clique complex; the nerve on random data; "
     "Proposition 2.12 on random n-lemmas against random resolved data; Theorem 2.16(b) for n ≤ 7 with infeasibility certificates; Helly's bound on random half-line and half-plane families (Fourier–Motzkin over ℚ); the interval-chain n-lemmas of Example 2.17 for n ≤ 8", "PASS 6918 / FAIL 0"],
    ["su3/colour_check.py", "Appendix C: singlet multiplicities by Weyl integration (fundamentals for N<sub>c</sub> ≤ 5; quarks and antiquarks for N<sub>c</sub> ≤ 4, at most 7 constituents); "
     "minimal neutral clusters and the centre criterion; joint exchange eigenspaces in (ℂ<super>N<sub>c</sub></super>)<super>⊗3</super>, N<sub>c</sub> = 2, 3, 4; "
     "det G = 6|⟨ε̂|·⟩|², Cauchy–Binet, diagonal carriers (exact)", "PASS 22610 / FAIL 0"],
    ["hodge_check.py", "Betti numbers and Hodge Laplacian kernels of ∂Δ<sub>K</sub> and Δ<sub>K</sub> for n ≤ 6; the harmonic circulation of the trilemma (exact)", "PASS 12 / FAIL 0"],
    ["partial_check.py", "val(<b>C</b>), val(<b>U</b>), val(ℳ); maximal elements of ℳ (floating-point LP, 1/20 grid)", "numerical; PASS 7 / FAIL 0"],
    ["falsify/arb/ (6 scripts)", "exact or Arb-certified: LP optima with dual certificates (Proposition 4.2); inertia by exact characteristic polynomials (Propositions 3.12, 3.13, 3.15, 7.5); B<sub>3</sub> (Proposition 3.3); SE(3) 7/8; Markov figure values; 82% and 98% (Section 8); closed-form flows (Propositions 5.8–5.10); the Figure 15 grid shares (validated integration) and brackets for the true basin areas", "PASS 2746 / FAIL 0"],
    ["games/check_games.py", "payoff tables, thresholds, exact minimum 4/3 (KKT), m-player expectation for m ≤ 7", "PASS 41 / FAIL 0"],
    ["games/clifford_fermion.py", "Proposition 7.2–7.3 (CAR in full, Cl(3,3) relations, spans, non-membership, ê<sub>K</sub>)", "PASS 23 / FAIL 0"],
    ["games/clifford_exact.py, clifford2_exact.py", "the same, in exact integer and sympy arithmetic; Pauli lift, preimages, quaternion basis", "PASS 17 / FAIL 0; PASS 7 / FAIL 0"],
    ["su3/bloch_check.py", "Proposition 3.14: trace, ball and sphere on exact rational samples, poles, centre, apex, boost dilation (sympy)", "PASS 513 / FAIL 0"],
    ["su3/linalg_check.py", "Propositions 3.5, 3.8, 3.12(d), 3.13 and Lemma 4.4 (exact rational and sympy)", "PASS 92 / FAIL 0"],
    ["semigroup/gen_certificates.py", "rebuilds the monoids of Table 2 and re-checks every certificate condition", "PASS 20 / FAIL 0"],
    ["oy/oy_check.py", "Appendix Oy: the minyan for |K| ≤ 14 (exhaustive); 4000 random runs of length ≤ 6 (numerical) of a restricted generation axiom (objections in {0, …, 9}, at most two added per step, Res monotone and inside Obj, so (a) holds by construction; on all 54 states with objections in {0, 1, 2} the generator is checked to equal the successors the axiom allows) (Proposition Oy.2, Corollary Oy.3, attainment at isolated times); Example Oy.4 (exact)", "PASS 80454 / FAIL 0"],
    ["src/plots.py", "basin shares of Figure 15 on a grid (certified in games_arb.py)", "numerical"],
    ["trilemma_test.py", "B<sub>3</sub> stabilisers (exact); best guaranteed levels 2/3, 0, 1/2 (LP); SE(3) share 7/8 (exact, Monte Carlo agrees); encodings, Bargmann phase, Markov illustration (numerical, numpy/scipy)", "PASS 30 / FAIL 0"],
], [1.45 * inch, W - 2.65 * inch, 1.2 * inch], "Formal and computational artefacts.", split=True))
S.append(P("<b>Cross-check against Physlib.</b> The bridge files restate the paper's definitions and prove that they agree with Physlib's: "
           "the coordinates ζ are Physlib's contravariant Pauli-basis coordinates, the signature is (+, −, −, −) in both, and the Gell-Mann matrices, "
           "their normalisation tr(λ<sub>a</sub>λ<sub>b</sub>) = 2δ<sub>ab</sub> and the sign convention of Cl(3,0) agree. One convention differs: "
           "Physlib's SL(2, ℂ) → Lorentz map acts on covariant coordinates, so the matrix that moves ζ in Proposition 3.13(c) is ηΛη, not Physlib's Λ "
           "(boost_convention; LorentzCover.lean uses ηΛη). Physlib's Lie bracket on su(N) is i(ab − ba); the paper brackets no su(3) elements. "
           "Physlib has no counterpart for the frustration of Section 2, the vector-field bracket of Section 5, the operators of Proposition 7.2, "
           "Cl(3,3) and Spin<super>+</super>(3,3) in Propositions 7.3(a) and 7.5, the SU(3) group statements of Propositions 3.3, 3.5 and 3.8(c), "
           "Appendix C, the stochastic matrices of Section 4 or the games, so those are not cross-checked."))
S.append(P("<b>Mutation testing.</b> Every check script was mutation-tested with mutmut's operators applied to the whole module: the fast scripts on every mutant, the seven slowest scripts and helly_z3.py, appc_z3.py and games_z3.py on seeded random samples. Checks that a non-equivalent mutant survived were strengthened, and the counts above include them. Full-spectrum testing (every mutant of every script) is planned on many-core hardware."))
S.append(P("<b>Not formalised.</b> In the Hodge paragraph after Lemma 2.5, the Betti numbers and the Hodge-theorem identification for all n, "
           "and the kernel computations for n ≠ 3 (these rest on the cited discrete Hodge theorem and on "
           "hodge_check.py for 2 ≤ n ≤ 6; Mathlib has no simplicial homology); the inertia triple in Proposition 3.12(a), derived in the text from the formalised positive semidefiniteness and rank; the symplectic notion of moment polytope in Proposition 3.5 "
           "(the map ℂP² → Δ² itself is formalised); the identification of permutation matrices with the Weyl group of SU(3) in "
           "Proposition 3.8(c) (the matrices and their action are formalised), and the converse that only monomial h induce maps on Born weights; the explicit sign matrices of Proposition 7.2 for |K| ≠ 3; "
           "Proposition 2.12(b), the spin reformulation after Proposition 2.13 and Remark 2.14 (all proved in the text); the aside on Spin<super>+</super>(3,3) ≅ SL(4,ℝ) and half-spin representations in Proposition 7.5; Proposition 3.15; in Appendix C, Proposition C.2(c), C.3(a), C.4(c) and C.5(b), (c) (proved in the text and computed), and Remarks C.6, C.7; the general Möbius action in the paragraph after Proposition 3.14 (only the boost is formalised); Proposition 4.2(b) for ℳ, (d), (e) and <b>U</b> ⊆ <b>C</b> (proved in the text); in Proposition 8.3, (b) 'Hare is safe' and the inequality 4 ≠ −3 in (d) (by hand); the partial-map parts of Theorem 5.4 and Proposition 5.6 (binary_check.py only); the groupoid step of Theorem 6.2; <b>Act</b><sub>r</sub> (built at monoid level only); Propositions 3.4, 3.6, 5.10 and 7.4 (proved in the text); the figures. "
           "Lean definitions copied between files (docs/ is not a Lake library) are textually identical to their originals.", "cap"))

# ============================================================ Appendix B
S.append(CondPageBreak(1.5 * inch))
S.append(P("Appendix B  Informal summary", "h1"))
S.append(P("<i>This appendix restates the paper in plain words. It makes no claims beyond those proved above; "
           "section numbers point to the precise statements.</i>", "eli"))
for t in [
    "<b>Three switches.</b> Picture three light switches: S (self-determination and security), D (democracy) and "
    "H (no crimes against humanity). The poster says that in one state at most two can be on, and lists the three "
    "ways of choosing which one stays off. It says two states can have all three on. An n-lemma is exactly this "
    "shape: all n together is impossible, but every way of dropping one is possible (§2).",
    "<b>The missing switch moves around.</b> The switch that is off is the deficit. Swapping which switch is off is a "
    "symmetry, and exactly 6 of the 48 symmetries of the cube of switch settings preserve the poster's three rows (§3). "
    "Smooth rotations, ordinary (SO(3)) or quantum (SU(3)), act only on an encoding that nothing in the poster supplies, and even then they do not move the poster's proportions consistently (§3).",
    "<b>Half-on switches.</b> If switches can be partly on, 'at most two on' can mean 'the total is at most 2' or 'at "
    "least one is fully off'. The first allows everyone two-thirds; the second does not. The mathematics cannot choose; "
    "the poster's slogan picks the second (§4).",
    "<b>One-way moves.</b> Real moves often cannot be undone. One-way moves form a monoid rather than a group; its only "
    "reversible moves are the 6 relabellings (§5). In one encoding, the order in which you fix things decides which row "
    "you end up in, and the head start from meeting the precondition first has an exact formula (§5).",
    "<b>Maps of routes.</b> Draw every state as a dot and every move as an arrow. Ignoring the precondition, the "
    "one-state and two-state maps are the same up to relabelling of where you can get to. Enforcing it, the two-state "
    "map has one genuinely new place: the state where the precondition still holds and all three switches are on (§6).",
    "<b>Flips are made of one-way steps.</b> Flipping a switch back and forth is reversible, but it is the sum of two "
    "one-way steps, 'turn on if off' and 'turn off if on', and the algebra of switch patterns makes this exact (§7).",
    "<b>Games.</b> The weakest-link game has three choices but only two goals (best outcome, safest outcome), so it is "
    "a dilemma, not a trilemma. With more players, moving up pays only if you trust each partner more, when partners move independently (§8).",
]:
    S.append(P(t, "eli"))

# ============================================================ Appendix C
S.append(CondPageBreak(1.5 * inch))
S.append(P("Appendix C  A mathematical walkabout: colour", "h1"))
S.append(P('“It was right there! How could I not?”', "epi"))
S.append(P('Look, if respect for physical reality is a non-negotiable requirement of my mathematical modeling choices, and SU(3) appears in the course of an investigation that already recovered SU(2) and Lorentzian geometry, what am I supposed to do? Politely avert my eyes? Pretend I didn’t see the Gell-Mann matrices lurking in the bushes?', "epi"))
S.append(P('What am I, an economist?', "epi"))
S.append(P('So naturally, I went on a mathematical walkabout. Better to explore the caves of the mathematical troll now than pay the epistemic troll toll later. One ought to establish which invariants survive, which structures are intrinsic, which are artifacts of representation, and where the physical correspondence breaks down before building anything of consequence atop them.', "epi"))
S.append(P('Besides, if there is a structural obstruction lurking somewhere in the algebra, I would much rather encounter it recreationally than professionally.', "epi"))
S.append(P('Enter the Dayman, slayer of the Nightman, champion of the Sun, master of Lie groups and friendship for everyone.', "epi"))
S.append(P('Anyway, I went looking for colour and came back with Davenport’s constant and a complementary theory of collective criticality.', "epi"))
S.append(P('These things happen.', "epi"))
S.append(P('Some call it interdisciplinary trespass. I call it checking the foundations before pouring the concrete.', "epi"))
S.append(P('A Procrustean bed with a proof attached is still a Procrustean bed. Reality possesses supreme epistemic authority, irrespective of the departmental jurisdiction under which it has the temerity to manifest itself.', "epi"))
S.append(P("— Sam Leizerman", "epia"))
S.append(P("<i>This appendix is exploratory and separate from the main results: nothing in the body depends on it, and "
           "nothing in it is a claim about quantum chromodynamics. Whether a colour singlet exists is a question of "
           "representation theory, not of confinement or dynamics. The statements are nevertheless exact and are labelled "
           "like those of the body.</i>", "eli"))
S.append(P("Section 3 carries the trilemma on ℂ<super>3</super> with SU(3) acting, which invites a comparison with quark "
           "colour, where SU(3) acts on the fundamental representation <b>3</b> = ℂ<super>3</super>. Two dictionaries are in "
           "play, and we keep them apart. In Proposition C.5 the rows of a carrier play the part of colour directions. In "
           "Definition C.1 to Proposition C.4 the set K is a set of constituents (quarks, antiquarks or tensor slots), and "
           "this second dictionary leads to a notion complementary to an n-lemma. We write N<sub>c</sub> ≥ 2 for the number "
           "of colours, <b>N</b><sub>c</sub> = ℂ<super>N<sub>c</sub></super> for the fundamental representation of "
           "SU(N<sub>c</sub>), <b>N</b><sub>c</sub>* for its dual, and ε for the Levi-Civita symbol."))
S.append(env("Definition", "C.1", "Let K be a finite nonempty set and ℛ ⊆ 2<super>K</super> any family, the <i>realisable</i> "
             "sets; ℛ need not be closed under taking subsets. (K, ℛ) is <i>critically collectively feasible</i> if K ∈ ℛ and "
             "no nonempty proper subset of K lies in ℛ.", tag=f"Lean: {M('CritFeasible')}, for ℛ given by zero sums"))
S.append(P("Compare Definition 2.2. In an n-lemma the whole fails while every proper subset succeeds, and the achievable "
           "family is closed under taking subsets. Here the whole succeeds while every nonempty proper subset fails. When "
           "|K| ≥ 2 no family closed under taking subsets can do this, since K ∈ ℛ would put every subset in ℛ; so "
           "Definition C.1 lies outside Definition 2.1. The first notion describes an irreducible collective obstruction, the "
           "second an irreducible collective realisation."))
S.append(env("Proposition", "C.2", "(Fundamentals.) (a) If N<sub>c</sub> ∤ k<sub>+</sub>, every SU(N<sub>c</sub>)-invariant k<sub>+</sub>-linear form "
             "on ℂ<super>N<sub>c</sub></super> is zero. (b) The determinant of N<sub>c</sub> vectors is SU(N<sub>c</sub>)-invariant "
             "and nonzero. (c) <b>N</b><sub>c</sub><super>⊗k<sub>+</sub></super> contains a nonzero invariant vector iff N<sub>c</sub> ∣ k<sub>+</sub>, "
             "and for k<sub>+</sub> = N<sub>c</sub> the invariants form the line spanned by ε, which is Λ<super>N<sub>c</sub></super>ℂ<super>N<sub>c</sub></super>.",
             tag=f"Lean (a), (b): {M('scalar_mem_SU')}, {M('no_singlet')}, {M('det_singlet')}, {M('det_singlet_ne_zero')}; "
                 f"(c): proof below and {M('colour_check.py')} (Weyl integration, N<sub>c</sub> ≤ 5, k<sub>+</sub> ≤ 2N<sub>c</sub>)"))
S.append(proof("(a) The scalar matrix e<super>2πi/N<sub>c</sub></super>·1 is unitary with determinant 1, so it lies in "
               "SU(N<sub>c</sub>); a k<sub>+</sub>-linear form f invariant under it satisfies f = e<super>2πik<sub>+</sub>/N<sub>c</sub></super>f with e<super>2πik<sub>+</sub>/N<sub>c</sub></super> ≠ 1, so "
               "it vanishes. (b) det(gM) = det g · det M = det M for g ∈ SU(N<sub>c</sub>), and the determinant of the standard "
               "basis is 1. (c) The same scalar matrix multiplies <b>N</b><sub>c</sub><super>⊗k<sub>+</sub></super> by "
               "e<super>2πik<sub>+</sub>/N<sub>c</sub></super>, so an invariant needs N<sub>c</sub> ∣ k<sub>+</sub>; conversely "
               "ε<super>⊗k<sub>+</sub>/N<sub>c</sub></super> is a nonzero invariant. For k<sub>+</sub> = N<sub>c</sub>, invariance under "
               "the diagonal matrices of SU(N<sub>c</sub>) forces every nonzero component T<sub>i<sub>1</sub>…i<sub>N<sub>c</sub></sub></sub> "
               "of an invariant T to have weight zero, so i<sub>1</sub>, …, i<sub>N<sub>c</sub></sub> uses each index the same number of "
               "times, hence once: the indices form a permutation. Invariance under the permutation matrices of SU(N<sub>c</sub>), "
               "with one entry negated when the permutation is odd, then gives T<sub>π(1)…π(N<sub>c</sub>)</sub> = sgn(π) "
               "T<sub>1…N<sub>c</sub></sub>, so T is a multiple of ε."))
S.append(P("Take K to be k<sub>+</sub> quarks and let J ∈ ℛ iff the tensor product of the members of J contains a singlet. For "
           "k<sub>+</sub> = N<sub>c</sub>, Proposition C.2 says that (K, ℛ) is critically collectively feasible. For N<sub>c</sub> = 3 this is "
           "the baryon: <b>3</b> ⊗ <b>3</b> ⊗ <b>3</b> = <b>1</b> ⊕ <b>8</b> ⊕ <b>8</b> ⊕ <b>10</b>, with singlet "
           "ε̂ = ε/√6, of norm 1, while <b>3</b> and <b>3</b> ⊗ <b>3</b> = <b>6</b> ⊕ <b>3</b>* contain none [24]."))
S.append(env("Proposition", "C.3", "(Quarks and antiquarks.) (a) The tensor product of k<sub>+</sub> copies of "
             "<b>N</b><sub>c</sub> and k<sub>−</sub> copies of <b>N</b><sub>c</sub>* contains a singlet iff k<sub>+</sub> ≡ "
             "k<sub>−</sub> (mod N<sub>c</sub>). (b) Give each constituent its centre charge ch, 1 for a quark and −1 for an "
             "antiquark, in ℤ/N<sub>c</sub>, and let J ∈ ℛ iff Σ<sub>i∈J</sub> ch(i) = 0. Then (K, ℛ) is critically "
             "collectively feasible iff K is a quark–antiquark pair, N<sub>c</sub> quarks, or N<sub>c</sub> antiquarks. In "
             "particular |K| ≤ N<sub>c</sub>.",
             tag=f"(a): proof below and {M('colour_check.py')} (N<sub>c</sub> ≤ 4, at most 7 constituents); "
                 f"(b): Lean {M('critFeasible_classify')}, {M('critFeasible_card_le')}, {M('critFeasible_pair')}, {M('critFeasible_const')}"))
S.append(proof("(a) The scalar matrix e<super>2πi/N<sub>c</sub></super>·1 acts on the product by "
               "e<super>2πi(k<sub>+</sub>−k<sub>−</sub>)/N<sub>c</sub></super>, so a singlet forces k<sub>+</sub> ≡ k<sub>−</sub>. "
               "Conversely, pair min(k<sub>+</sub>, k<sub>−</sub>) quarks with antiquarks by the invariant pairing of "
               "<b>N</b><sub>c</sub> with its dual, and group the remaining |k<sub>+</sub> − k<sub>−</sub>| constituents of one "
               "kind, a multiple of N<sub>c</sub>, into determinants; the tensor product of these invariants is a nonzero "
               "invariant. (b) If both kinds of constituent occur, a quark–antiquark pair inside K is neutral, so minimality forces K to be "
               "that pair. If all charges equal 1 (or all equal −1), J is neutral iff N<sub>c</sub> divides |J|, and minimality "
               "forces |K| = N<sub>c</sub>. The converse is the same computation."))
S.append(P("By (a), ℛ in (b) is exactly the family of constituent sets that admit a colour singlet, so the minimal "
           "colour-neutral clusters of quarks and antiquarks are a quark–antiquark pair, N<sub>c</sub> quarks and "
           "N<sub>c</sub> antiquarks; for N<sub>c</sub> = 3 these are the quark contents of mesons, baryons and "
           "antibaryons. Clusters such as two quarks with two antiquarks (the content of a tetraquark) are neutral but not "
           "minimal, since they contain a neutral quark–antiquark pair. This is a statement about representation theory only: it neither predicts nor excludes any hadron. "
           "For charges anywhere in ℤ/N<sub>c</sub>, a minimal zero-sum sequence has length at most the Davenport constant of "
           "ℤ/N<sub>c</sub>, which is N<sub>c</sub> [25], attained by N<sub>c</sub> equal charges 1. For constituents in "
           "other irreducible representations (on which the centre acts by scalars) the centre charge is still necessary for a singlet but no longer sufficient (the adjoint "
           "<b>8</b> has centre charge 0 and no singlet), so that bound concerns zero-sum charge sequences, not singlets."))
S.append(env("Proposition", "C.4", "(Exchange parity.) Let S<sub>3</sub> act linearly on a complex vector space V, for instance "
             "on <b>N</b><sub>c</sub><super>⊗3</super> by permuting the tensor slots. A <i>constraint</i> asks a transposition τ "
             "(an element of S<sub>3</sub>, as in Section 3, now permuting slots) to act on a nonzero vector x by +1 (symmetric) or by −1 (antisymmetric). (a) Constraints on two distinct "
             "transpositions can hold for the same x only if both are symmetric or both antisymmetric. (b) If a family has at least two "
             "constraints and every two of them hold for a common x, then all of them do; hence, for a finite set K of such constraints, with X = V ∖ {0} and k ∈ σ(x) iff x satisfies k, "
             "(X, K, σ) is not an n-lemma for any n ≥ 3 (X is infinite; finiteness is not used, as before Theorem 2.16). (c) On <b>N</b><sub>c</sub><super>⊗3</super>, two constraints on distinct transpositions hold "
             "together iff both are symmetric, or both are antisymmetric and N<sub>c</sub> ≥ 3.",
             tag=f"Lean (a), (b), any representation: {M('braid')}, {M('third')}, {M('exch_eigen_eq')}, {M('exch_pairwise_all')}, "
                 f"{M('exch_not_nlemma')}; (c): {M('colour_check.py')} (N<sub>c</sub> = 2, 3, 4, exact)"))
S.append(proof("(a) Distinct transpositions τ, τ′ of three slots satisfy ττ′τ = τ′ττ′. Applied to x, the left side "
               "multiplies x by the sign of τ twice and the sign of τ′ once, the right side the other way round; since signs "
               "square to 1, the two signs agree. (b) By (a), and because one operator has one eigenvalue on x, all constraints "
               "of a pairwise-compatible family carry the same sign. If they all concern one transposition, any witness of a "
               "pair works. Otherwise a witness x of two constraints on τ ≠ τ′ is an eigenvector, with that sign, of τ, τ′ and "
               "ττ′τ, which are all three transpositions. (c) A common eigenvector of two distinct transpositions with the same "
               "sign spans the trivial or the sign representation of S<sub>3</sub>; the first occurs in every "
               "<b>N</b><sub>c</sub><super>⊗3</super> (e<sub>1</sub>⊗e<sub>1</sub>⊗e<sub>1</sub>), the second iff "
               "Λ<super>3</super>ℂ<super>N<sub>c</sub></super> ≠ 0, i.e. N<sub>c</sub> ≥ 3."))
S.append(P("Proposition C.4(b) holds in every representation; which pairs are compatible, (c), depends on the "
           "representation. For example, on <b>3</b><super>⊗3</super> take c<sub>12</sub>: (12) antisymmetric, c<sub>23</sub>: (23) antisymmetric, "
           "c<sub>13</sub>: (13) symmetric. The achievable family is {∅, {c<sub>12</sub>}, {c<sub>23</sub>}, {c<sub>13</sub>}, {c<sub>12</sub>, c<sub>23</sub>}}: c<sub>12</sub> and c<sub>23</sub> together force the singlet ε, and "
           "c<sub>13</sub> conflicts with each of them. It is not a trilemma, as (b) requires."))
S.append(env("Proposition", "C.5", "(The determinant bridge.) (a) For square Ψ, det(ΨΨ†) = |det Ψ|<super>2</super>. "
             "(b) For Ψ ∈ ℂ<super>3×3</super> with columns Ψ<sub>•1</sub>, Ψ<sub>•2</sub>, Ψ<sub>•3</sub>, det Ψ = "
             "Σ<sub>i,j,k</sub> ε<sub>ijk</sub>Ψ<sub>i1</sub>Ψ<sub>j2</sub>Ψ<sub>k3</sub>; so, with G = ΨΨ†, with the normalised singlet ε̂ = ε/√6, "
             "det G = 6 |⟨ε̂|Ψ<sub>•1</sub>⊗Ψ<sub>•2</sub>⊗Ψ<sub>•3</sub>⟩|<super>2</super>. (c) For "
             "Ψ ∈ ℂ<super>3×ℓ</super> with ℓ ≥ 3, det G is the sum of |det Ψ<sub>C</sub>|<super>2</super> over the "
             "3-element sets C of columns (Cauchy–Binet), that is, 6 times the sum of the squared singlet overlaps of all "
             "triples of columns. (d) For the diagonal carriers of Definition 3.11, det G<sub>v</sub> ≠ 0 iff v = (0,0,0).",
             tag=f"Lean (a), (d): {M('det_closure')}, {M('det_diag_carrier_ne_zero_iff')}; (b), (c): {M('colour_check.py')} (exact, Gaussian-rational carriers)"))
S.append(proof("(a) det(ΨΨ†) = det Ψ · det Ψ† = det Ψ · conj(det Ψ). (b) The first identity is the Leibniz formula, and "
               "⟨ε̂|Ψ<sub>•1</sub>⊗Ψ<sub>•2</sub>⊗Ψ<sub>•3</sub>⟩ = det Ψ/√6. (c) is the Cauchy–Binet formula for ΨΨ†. "
               "(d) G<sub>v</sub> = diag(δ(v)) has determinant Π<sub>i</sub> δ<sub>i</sub>(v)."))
S.append(P("Rank, determinant and contraction measure different things here: rank G is the dimension of the occupied carrier "
           "subspace (the deficit number on diagonal carriers, Proposition 3.12), det G its squared volume, and "
           "⟨ε̂|Ψ<sub>•1</sub>⊗Ψ<sub>•2</sub>⊗Ψ<sub>•3</sub>⟩ the singlet amplitude of a product of three colour vectors. In this "
           "dictionary a trilemma row, of rank 1, is one occupied colour direction, not one quark: carrier rank and particle "
           "number are different quantities. Among diagonal carriers, only the fully deficient vertex v = (0,0,0) has a "
           "nonzero singlet overlap."))
S.append(env("Remark", "C.6", "(Two bounds.) Theorem 2.16 and Proposition C.3 bound the order of two kinds of criticality "
             "by different means: convex geometry gives n ≤ dim E + 1 for minimal infeasibility (Helly), and additive "
             "combinatorics gives n ≤ N<sub>c</sub> for minimal neutrality (the Davenport constant). Both bounds are attained. "
             "The ring of Proposition 2.13 shares an algebraic pattern with the colour criterion, the composition of "
             "group-valued quantities into a global invariant: the ring is an n-lemma iff its ℤ/2 holonomy Σ υ<sub>i</sub> is "
             "nonzero, and a cluster is neutral iff its ℤ/N<sub>c</sub> centre charge is zero. One invariant detects an "
             "obstruction to consistency, the other the possibility of an invariant state; a holonomy and a centre charge are "
             "different things, and we claim no common mechanism, and no equivalence between the two bounds."))
S.append(env("Remark", "C.7", "(Scope.) The dictionaries of this appendix are formal. Colour states are gauge-internal and "
             "are not alternatives anyone chooses; the singlet criterion says which states are invariant, not which are "
             "realised; and confinement, the hypothesis that only singlets occur as free states, is a dynamical question about "
             "QCD (not proved for QCD) that nothing here addresses."))
S.append(P("<b>Open question.</b> Let <b>Sys</b> have objects (K, ℰ) with K finite and ℰ ⊆ 2<super>K</super>, and "
           "morphisms f : K → K′ with f(R) ∈ ℰ′ for all R ∈ ℰ. Call (K, ℰ) <i>critical</i> if K ∈ ℰ and no nonempty proper "
           "subset of K lies in ℰ. For X ≠ ∅, (X, K, σ) is critically infeasible iff (K, 2<super>K</super> ∖ F<sub>σ</sub>) is "
           "critical, and Definition C.1 is criticality of (K, ℛ). For a class ℒ of objects let ord(ℒ) be the supremum of |K| "
           "over its critical members. Let Conv<sub>d</sub> (d ≥ 1) be the class of objects (K, 2<super>K</super> ∖ F<sub>σ</sub>) "
           "arising from convex acceptance sets in ℝ<super>d</super>, and Zs<sub>Υ</sub> the class of objects "
           "(K, {J : Σ<sub>i∈J</sub> ch(i) = 0}) for maps ch : K → Υ into a finite abelian group Υ. Then ord(Conv<sub>d</sub>) = d + 1 "
           "(Theorem 2.16) and ord(Zs<sub>Υ</sub>) is the Davenport constant Dav(Υ) [25]; both satisfy ord ≥ ord + ord′ − 1 "
           "under ℝ<super>d</super> × ℝ<super>d′</super> and Υ ⊕ Υ′. Is there a monoidal product ⊠ on <b>Sys</b> with "
           "Conv<sub>d</sub> ⊠ Conv<sub>d′</sub> ⊆ Conv<sub>d+d′</sub> and Zs<sub>Υ</sub> ⊠ Zs<sub>Υ′</sub> ⊆ Zs<sub>Υ⊕Υ′</sub> such that "
           "ord(ℒ ⊠ ℬ) ≥ ord(ℒ) + ord(ℬ) − 1 for all classes ℒ, ℬ that have critical members? The tensor product of Definition 2.9 is not one: by "
           "Proposition 2.10(a), for X, X′ ≠ ∅ the minimal non-achievable sets of σ ⊗ σ′ are those of σ and of σ′, so it creates no larger "
           "critical object."))
S.append(P("<b>Coda.</b> This appendix was not planned; the theorems were already on the table. Section 3 puts an SU(3) "
           "representation in front of the reader, and an SU(3) representation invites the question of its colour singlets. "
           "The singlet criterion runs through the centre ℤ/N<sub>c</sub>, so the size of a minimal neutral cluster is a "
           "zero-sum problem, and the Davenport constant D(ℤ/N<sub>c</sub>) = N<sub>c</sub> arrives on its own. Leaving it "
           "there would have meant ignoring a perfectly good theorem. What results is a complement to the main paper rather "
           "than a digression. Critical infeasibility (Definition 2.2) asks how many constraints can fail jointly while every "
           "proper subfamily succeeds; critical collective feasibility (Definition C.1) asks how many constituents can succeed "
           "jointly while every nonempty proper subcluster fails. Each question has a sharp bound of its own kind. Helly's "
           "theorem gives n ≤ dim E + 1 for convex constraints, attained by n half-spaces in ℝ<super>n−1</super> "
           "(Theorem 2.16); the Davenport constant gives |K| ≤ N<sub>c</sub>, attained by N<sub>c</sub> quarks "
           "(Proposition C.3). One bound is geometric, set by the dimension of the ambient space; the other is additive, set "
           "by the order of the charge group. As Remark C.6 says, we claim no common mechanism; the open question above asks "
           "for a common monoidal structure under which both bounds behave alike."))
S.append(P("Appendix Oy  The Minyan Game: a semi-satirical eschatological walkabout", "h1"))
S.append(P('Nash: “The Minyan Game: On the Emergence of Supernumerary Opinions in Finite Jewish Populations.”', "epioy"))
S.append(P('Harsanyi: “We begin with ten agents and twelve opinions.”', "epioy"))
S.append(P('Schelling: “Are opinions conserved?”', "epioy"))
S.append(P('Nash: “Empirically, no.”', "epioy"))
S.append(P('Harsanyi: “Then we require an endogenous opinion-generation mechanism.”', "epioy"))
S.append(P('Schelling: “Every attempt at consensus creates an opportunity for a novel objection.”', "epioy"))
S.append(P('Nash: “Excellent. Consensus itself becomes a source of perturbation.”', "epioy"))
S.append(P("— an imagined dialogue", "epia"))
S.append(P("<i>This appendix is semi-satirical: its jokes are jokes, and its numbered statements are exact and labelled like those "
           "of the body. Nothing in the body depends on it.</i>", "eli"))
S.append(P("Ten agents and twelve opinions is the classical joke. Read as a formal context (Definition 2.1) it is no paradox: "
           "holding an opinion is a relation between agents and opinions, not a function, so the number of opinions on record "
           "may exceed the number of agents. The interesting feature is dynamic. In deliberation the strategy space is not fixed: "
           "deliberating produces new objections, interpretations and positions, so convergence is sought over a set that the "
           "search itself enlarges. We isolate that mechanism in one axiom and ask what it forces. Three desiderata are in play: "
           "<i>consensus</i> (everyone agrees), <i>independence</i> (everyone keeps an independent judgment) and "
           "<i>exhaustiveness</i> (every objection on record has been considered)."))
S.append(env("Definition", "Oy.1", "(Deliberation.) Fix a finite nonempty set Ag of m agents and a set O of possible objections. A <i>deliberation</i> is a sequence of states "
             "s<sub>t</sub> = (Obj<sub>t</sub>, Res<sub>t</sub>, con<sub>t</sub>), t ∈ ℕ, where Obj<sub>t</sub> ⊆ O is the finite set of "
             "objections on record, Res<sub>t</sub> ⊆ O the finite set of objections already considered, and con<sub>t</sub> ∈ {0, 1} records "
             "whether the agents currently agree. Write Con<sub>t</sub> for con<sub>t</sub> = 1 and Exh<sub>t</sub> for "
             "Obj<sub>t</sub> ⊆ Res<sub>t</sub>. The deliberation obeys the <i>generation axiom</i> if, for every t, "
             "Obj<sub>t</sub> ⊆ Obj<sub>t+1</sub> (the record forgets nothing, minority opinions included), and Con<sub>t</sub> implies "
             "that some o ∈ Obj<sub>t+1</sub> ∖ Obj<sub>t</sub> has o ∉ Res<sub>t+1</sub> (every consensus is followed by a new "
             "objection not yet considered). The axiom does not refer to Ag: con<sub>t</sub> is a bare flag, and Ag enters only through m in Proposition Oy.2(c) and through Example Oy.4.", tag=f"Lean: {M('State')}, {M('Exh')}, {M('Generates')} (definitions; O = ℕ, agents not modelled)"))
S.append(env("Proposition", "Oy.2", "Under the generation axiom: (a) Con<sub>t</sub> implies ¬Exh<sub>t+1</sub>. "
             "(b) |Obj<sub>t</sub>| ≥ |Obj<sub>0</sub>| + #{u &lt; t : Con<sub>u</sub>}. (c) If #{u &lt; t : Con<sub>u</sub>} &gt; "
             "m − |Obj<sub>0</sub>|, then |Obj<sub>t</sub>| &gt; m: the record holds more objections than there are agents. So the "
             "joke's premise, more opinions than agents (reading opinions as objections on record), follows from the generation "
             "axiom once consensus has recurred often enough; it need not be assumed.",
             tag=f"Lean: {M('not_exh_succ')}, {M('card_step')}, {M('card_ge')}, {M('card_gt')}; numerical: {M('oy_check.py')} (4000 random runs of length ≤ 6)"))
S.append(proof("(a) The new objection o lies in Obj<sub>t+1</sub> but not in Res<sub>t+1</sub>. (b) Induction on t: the record "
               "never shrinks, and after a consensus it gains an element o ∉ Obj<sub>t</sub>. (c) follows from (b)."))
S.append(env("Corollary", "Oy.3", "(The end of days is not a time.) Under the generation axiom no two consecutive times both "
             "have consensus and exhaustiveness; in particular there is no t<sub>0</sub> with Con<sub>t</sub> and Exh<sub>t</sub> for "
             "all t ≥ t<sub>0</sub>.", tag=f"Lean: {M('not_exh_succ')} (first clause, via the stronger Proposition Oy.2(a)), {M('no_eschaton')} (second clause); numerical: {M('oy_check.py')} (4000 random runs of length ≤ 6)"))
S.append(proof("If Con<sub>t</sub> and Exh<sub>t</sub> and Con<sub>t+1</sub> and Exh<sub>t+1</sub>, Proposition Oy.2(a) "
               "contradicts Exh<sub>t+1</sub>."))
S.append(P("Consensus with exhaustiveness can hold at an isolated time (oy_check.py exhibits runs in which it does); what the "
           "axiom forbids is its persistence. The obstruction therefore concerns transitions between states; it does not say, as "
           "an n-lemma of Section 2 does, that some combination of desiderata is held by no state. The static version is not a trilemma "
           "at all:"))
S.append(env("Example", "Oy.4", "(Static deliberation.) Let X be the set of records (v, Dep, Obj, Res) with v : Ag → {0, 1} "
             "the verdicts of the m agents, Dep ⊆ Ag × Ag an irreflexive relation (a copies b), and Res ⊆ Obj ⊆ O, where O is "
             "now taken finite; let K = {Con, Ind, Exh} with Con ∈ σ(x) iff v is constant, Ind ∈ σ(x) iff Dep = ∅, and Exh ∈ σ(x) iff "
             "Res = Obj. A unanimous record without copying and with every objection considered satisfies all three, so "
             "K ∈ F<sub>σ</sub> and (X, K, σ) is not an n-lemma for any n (Proposition 2.8). Independence does not preclude agreement.",
             tag=f"Computation: {M('oy_check.py')}"))
S.append(env("Proposition", "Oy.5", "(The minyan.) Let K be a finite nonempty set of people who count for a minyan under a community's "
             "rule, and let J ∈ ℛ iff |J| ≥ 10. Then (K, ℛ) is critically collectively feasible (Definition C.1) iff |K| = 10. "
             "The family ℛ is closed under adding members, unlike the zero-sum families of Proposition C.3, which are not, and "
             "unlike the achievable families of Section 2, which are closed under removing them.",
             tag=f"Lean: {M('minyan')}; Computation: {M('oy_check.py')} (|K| ≤ 14)"))
S.append(proof("If |K| ≥ 11, any ten members form a nonempty proper subset in ℛ; if |K| = 10, every proper subset has fewer than "
               "ten members; if |K| ≤ 9, K ∉ ℛ."))
S.append(env("Remark", "Oy.6", "(Teiku.) When a Talmudic question is left unresolved the text says <i>teiku</i>, 'let it "
             "stand'; a later folk etymology reads the word as an acronym for the tradition that Elijah the Tishbite will resolve "
             "questions and difficulties. In the language of this paper, Elijah adjoins an alternative x<sub>∞</sub> with "
             "σ(x<sub>∞</sub>) = K, and by Proposition 2.8 no n-lemma survives that. Corollary Oy.3 says why the adjunction is "
             "deferred: under the generation axiom consensus with exhaustiveness never holds at two consecutive times, so a "
             "stable resolution has to come from outside the "
             "dynamics."))
S.append(env("Remark", "Oy.7", "(Higher order, and kashrut.) Disagreement over conclusions, over premises, and over the rules "
             "governing disagreement may be modelled as a tower of formal contexts, each level supplying the desiderata of the "
             "next; whether, in such a model, critical infeasibility can first appear at level k with every lower level resolved is "
             "not posed here as an open question, and is left to the reader, and to the "
             "reader's grandchildren. The question whether an equilibrium is kosher is a constraint on X itself: it asks whether a "
             "profile is admissible before any σ is evaluated. No payoff function has been specified, and none is needed: no "
             "statement above involves payoffs. By the generation axiom, this is not the last objection."))
S.append(P("<b>Coda.</b>", "epioy"))
S.append(P('Harsanyi: “We need to distinguish disagreement over conclusions from disagreement over the premises.”', "epioy"))
S.append(P('Schelling: “And disagreement over the rules governing disagreement.”', "epioy"))
S.append(P('Nash: “Higher-order games.”', "epioy"))
S.append(P('Harsanyi: “Potentially recursive.”', "epioy"))
S.append(P('Schelling: “What happens when two rabbis reach an equilibrium?”', "epioy"))
S.append(P('Nash: “A third disputes its existence conditions.”', "epioy"))
S.append(P('Harsanyi: “And the fourth?”', "epioy"))
S.append(P('Nash: “Accepts the proof but disputes its interpretation.”', "epioy"))
S.append(P('Schelling: “And the fifth?”', "epioy"))
S.append(P('Nash: “Asks whether the equilibrium is kosher.”', "epioy"))
S.append(P('Harsanyi: “We haven’t even specified the payoff function.”', "epioy"))
S.append(P('Nash: “Put that in Appendix Oy.”', "epioy"))

pdfmetrics.registerFont(TTFont("Comic", os.path.join(D, "fonts", "ComicNeue-Regular.ttf")))
pdfmetrics.registerFont(TTFont("ComicB", os.path.join(D, "fonts", "ComicNeue-Bold.ttf")))
st["dp"] = ParagraphStyle("dp", fontName="ComicB", fontSize=34, leading=40, alignment=TA_CENTER, textColor=INK)
st["dp2"] = ParagraphStyle("dp2", fontName="Comic", fontSize=16, leading=20, alignment=TA_CENTER, textColor=INK)
st["dp3"] = ParagraphStyle("dp3", fontName="Se", fontSize=9.5, leading=12, alignment=TA_CENTER, textColor=INK2)
S.append(PageBreak())
S.append(Spacer(1, 2.2 * inch))
S.append(P("DON’T PANIC", "dp"))
S.append(Spacer(1, 0.25 * inch))
S.append(P("Grab a towel.", "dp2"))
S.append(Spacer(1, 0.45 * inch))
S.append(P("After D. Adams [26].", "dp3"))

def footer(c, d):
    c.saveState(); c.setFont("Se", 7.5); c.setFillColor(INK2)
    c.drawCentredString(letter[0] / 2, 0.5 * inch, str(d.page)); c.restoreState()

out = os.path.join(D, "..", "nlemmas_paper.pdf")
class TocDoc(SimpleDocTemplate):
    """Numbered section headings (h1, and h2 beginning with a digit) go to the clickable contents and the PDF outline."""
    def afterFlowable(self, f):
        if not isinstance(f, Paragraph) or f.style.name not in ("h1", "h2"): return
        text = f.getPlainText().strip()
        if f.style.name == "h2" and not _re.match(r"\d", text): return
        if text in ("Contents",): return
        level = 0 if f.style.name == "h1" else 1
        key = "sec%s" % self.seq.nextf("toc")
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=level == 0)
        self.notify("TOCEntry", (level, text, self.page, key))

TocDoc(out, pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch, topMargin=0.75 * inch,
                  bottomMargin=0.8 * inch, title="Critical Infeasibility: n-Lemmas, Higher-Order Obstructions and the One-State Trilemma", author="Sam Leizerman").multiBuild(
    S, onFirstPage=footer, onLaterPages=footer)
print(out, "italic font:", ITAL)
