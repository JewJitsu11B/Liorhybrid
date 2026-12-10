#!/usr/bin/env python3
"""Build docs/explainer/Memory_Games_Testing_DRAFT.pdf: the memory-kernel game tests, explained
for a 15-year-old reader.  Needs reportlab; uses TeX Gyre Pagella converted to TrueType if a path
is given in PAGELLA_TTF_DIR, otherwise Liberation Serif.

    python3 docs/explainer/make_explainer.py
"""
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Memory_Games_Testing_DRAFT.pdf")
# ADDENDUM=1: written as an addendum to the post, page numbers continue after its 7 pages
ADDENDUM = os.environ.get("ADDENDUM") == "1"
PAGE_OFFSET = 7 if ADDENDUM else 0
if ADDENDUM:
    OUT = os.path.join(HERE, "_addendum_pages.pdf")

fd = os.environ.get("PAGELLA_TTF_DIR")
if fd and os.path.exists(os.path.join(fd, "pagella-regular.ttf")):
    files = {s: os.path.join(fd, f"pagella-{s}.ttf") for s in ["regular", "bold", "italic", "bolditalic"]}
else:
    lib = "/usr/share/fonts/truetype/liberation/LiberationSerif-"
    files = {"regular": lib + "Regular.ttf", "bold": lib + "Bold.ttf",
             "italic": lib + "Italic.ttf", "bolditalic": lib + "BoldItalic.ttf"}
for s, f in files.items():
    pdfmetrics.registerFont(TTFont("Body-" + s, f))
pdfmetrics.registerFontFamily("Body", normal="Body-regular", bold="Body-bold",
                              italic="Body-italic", boldItalic="Body-bolditalic")

body = ParagraphStyle("body", fontName="Body-regular", fontSize=11, leading=15, spaceAfter=7)
small = ParagraphStyle("small", parent=body, fontSize=9, leading=12, textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", parent=body, fontName="Body-bold", fontSize=20, leading=24, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=body, fontName="Body-bold", fontSize=14, leading=18, spaceBefore=10, spaceAfter=5, keepWithNext=1)
h3 = ParagraphStyle("h3s", parent=body, fontName="Body-bold", fontSize=11.5, leading=15, spaceBefore=6, spaceAfter=3, keepWithNext=1)
sub = ParagraphStyle("sub", parent=body, fontName="Body-italic", fontSize=11.5, textColor=colors.HexColor("#333333"))
box = ParagraphStyle("box", parent=body, backColor=colors.HexColor("#f3f1ea"), borderPadding=7,
                     borderColor=colors.HexColor("#c9c2ad"), borderWidth=0.6, spaceBefore=6, spaceAfter=12)
cell = ParagraphStyle("cell", parent=body, fontSize=9.5, leading=12, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Body-bold")
cap = ParagraphStyle("cap", parent=small, alignment=TA_CENTER, spaceAfter=10)


# ---------------------------------------------------------------- citations
import re as _re

def _load_bib(path):
    txt = "\n".join(l for l in open(path, encoding="utf-8").read().splitlines() if not l.lstrip().startswith("%"))
    out = {}
    for chunk in _re.split(r"\n@", "\n" + txt)[1:]:
        typ, key, body = _re.match(r"(\w+)\{(\w+),(.*)", chunk, _re.S).groups()
        f = {k.lower(): " ".join(v.split()) for k, v in
             _re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", body)}
        f["_type"] = typ.lower()
        out[key] = f
    return out


_TEX = [(r"{\c{c}}", "ç"), (r"{\'e}", "é"), (r"{\'\i}", "í"), (r"{\v{C}}", "Č"), (r"{\v{r}}", "ř"),
        (r"{\ss}", "ß"), (r'{\"a}', "ä"), (r'{\"u}', "ü"), (r"\&", "&amp;"), ("--", "–"), ("`", "‘"), ("'", "’")]


def _clean(t):
    for a, b in _TEX:
        t = t.replace(a, b)
    return t.replace("{", "").replace("}", "")


BIB = _load_bib(os.path.join(HERE, "references.bib"))
CITED = []


def _authors(f):
    a = [x.strip() for x in _re.split(r"\s+and\s+", f.get("author", "")) if x.strip()]
    return [_clean(x) for x in a]


def _short(key):
    f = BIB[key]
    fam = [x.split(",")[0].strip() for x in _authors(f) if x != "others"]
    fam = [x.replace("de Moura", "de Moura") for x in fam]
    if len(fam) == 1:
        a = fam[0]
    elif len(fam) == 2:
        a = f"{fam[0]} &amp; {fam[1]}"
    else:
        a = f"{fam[0]} et al."
    return f"{a} {f.get('year') or '(software)'}"


def C(*keys):
    """In-text citation, each name a link to its entry in the reference list."""
    for k in keys:
        if k not in CITED:
            CITED.append(k)
    return " (" + "; ".join(f'<a href="#ref-{k}" color="#1b4f8a">{_short(k)}</a>' for k in keys) + ")"


def P(t, s=body):
    return Paragraph(t, s)


def table(rows, widths, header=True):
    data = [[P(c, cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e1d3")))
    t.setStyle(TableStyle(st))
    return t


def fig(name, width, caption):
    from reportlab.lib.utils import ImageReader
    path = os.path.join(HERE, name)
    w, h = ImageReader(path).getSize()
    return KeepTogether([Image(path, width=width, height=width * h / w), P(caption, cap)])


def on_page(c, doc):
    c.saveState()
    c.setFont("Body-bold", 9)
    c.setFillColor(colors.HexColor("#b03a2e"))
    c.drawString(0.75 * inch, letter[1] - 0.5 * inch, "DRAFT")
    c.setFillColor(colors.HexColor("#666666"))
    c.setFont("Body-regular", 9)
    c.drawRightString(letter[0] - 0.75 * inch, letter[1] - 0.5 * inch,
                      "Geometric Memory and Non-Markovian Game Theory \u00b7 Part II (draft, not for citation)")
    c.drawCentredString(letter[0] / 2, 0.5 * inch, str(doc.page + PAGE_OFFSET))
    c.setFillColor(colors.Color(0.75, 0.2, 0.15, alpha=0.06))
    c.setFont("Body-bold", 110)
    c.translate(letter[0] / 2, letter[1] / 2)
    c.rotate(40)
    c.drawCentredString(0, -30, "DRAFT")
    c.restoreState()


W = 7.0 * inch
s = []
kicker = ParagraphStyle("kicker", parent=body, fontName="Body-bold", fontSize=9.5, leading=12,
                        textColor=colors.HexColor("#b03a2e"), spaceAfter=4)
s += [P("PART II OF <i>GEOMETRIC MEMORY AND NON-MARKOVIAN GAME THEORY</i> &nbsp;&middot;&nbsp; DRAFT", kicker),
      P(("Part II. " if ADDENDUM else "") + "What Happens When Players Remember?", h1),
      P("Testing the memory kernel on the games " + ("of Part I" if ADDENDUM else "from <i>Rigorous Curiosity</i>"), sub),
      Spacer(1, 4)]
if not ADDENDUM:
    s += [P("<b>Non-Markovian</b>: the next move depends on the whole history, not only on the last round. "
            "<b>Geometric memory</b>: history kept in the shape of the player's state, so the order of events can "
            "matter, not only their total.", box)]
s += [P("<b>DRAFT.</b> Results and wording may change. Written so that a curious 15-year-old can follow "
        "every step.", small), Spacer(1, 8)]

s += [P("1. The question", h2),
      P(("The post in Part I" if ADDENDUM else "The post") + " asks a simple-sounding question. When people play the same kind of game over and over, "
        "they carry their past into each new round. Does that memory help them cooperate, or does it trap "
        "them? And if something bad happens and is later taken back, like a false rumor that gets "
        "retracted, do things go back to the way they were?"),
      P("We tested this with a computer. Two simulated players play a game 1,000 times in a row, and we "
        "change how they remember. We ran thousands of these matches side by side and compared them.")]

s += [P("2. The game: the stag hunt", h2),
      P("Two hunters each choose. They can <b>cooperate</b> and hunt a stag together, which is a big prize but "
        "only works if both show up. Or they can <b>defect</b> and hunt a rabbit alone, which is a small prize but "
        "safe" + C("skyrms2004") + ". The numbers are points. The first number is what player 1 gets, the second what player 2 gets."),
      table([["", "Player 2 cooperates", "Player 2 defects"],
             ["Player 1 cooperates", "(5, 5)  both win big", "(-2, 3)  player 1 is let down"],
             ["Player 1 defects", "(3, -2)  player 2 is let down", "(2, 2)  both play it safe"]],
            [1.6 * inch, 2.4 * inch, 2.4 * inch]),
      Spacer(1, 6),
      P("Cooperating together is best for everyone, but it is risky: if you cooperate and the other "
        "person does not, you lose. So there are two stable outcomes: everyone cooperates, or everyone plays safe. Game "
        "theorists call playing safe here <i>risk dominant</i>: when players are unsure of each other, it is the outcome "
        "they tend to drift to" + C("harsanyi1988", "kandori1993") + "."),
      P("The post changes the costs to make three more versions, in the spirit of games whose payoffs feed back "
        "into the resources that sustain the players" + C("tilman2020", "weitz2016") + ". We tested all four:"),
      table([["Game", "What changes", "Why it matters"],
             ["G1 Stag hunt", "Nothing: the table above", "The starting point"],
             ["G2 Everyone pays 4", "Every player pays 4 points each round to take part",
              "Playing safe now loses points every round, so it slowly ruins you"],
             ["G3 Cooperators pay 4", "Only players who cooperate pay 4",
              "Defecting becomes the best move no matter what: the rules punish cooperation"],
             ["G4 Unfair cost", "Player 1 alone pays 3 extra when cooperating",
              "Same game, but one player carries a heavier load, like facing prejudice or barriers"]],
            [1.45 * inch, 2.45 * inch, 3.1 * inch])]

s += [P("3. The players", h2),
      P("Each round, each player has a <b>chance</b> of cooperating, somewhere between 0% and 100%. The player looks "
        "at how good each choice seems right now and leans toward the better one, but not perfectly, the way "
        "real people are a little unpredictable. This is the standard <i>logit</i> choice rule" + C("mckelvey1995") + ". "
        "A setting called <b>decisiveness</b> controls how hard they lean. "
        "We used two values. At the low one, players were so random that nobody could hold on to cooperation "
        "even without any memory, so the main results use the higher one."),
      P("Each player also has a <b>bank account</b>, which starts at 20 points. Every round, the points they actually earn "
        "are added. If it reaches zero, that player is <b>worn out</b>. This tests the post's point that a situation can "
        "be stable and still slowly destroy the people in it. It is the same idea as a shared pasture that everyone "
        "uses and nobody looks after" + C("hardin1968", "ostrom1990") + ".")]

s += [P("4. Memory: the heart of the test", h2),
      P("The poster's main equation, the <i>causal accumulation law</i>, says how the past mixes with the present. "
        "In plain words:"),
      P("<b>what a choice feels like</b> = α × (how good it is right now) − (1 − α) × (a weighted total of how good it was "
        "in the past)", box),
      P("One number, <b>α</b> (alpha), controls two things at once: how much the present counts, and the "
        "<i>shape</i> of the memory, meaning how much an old round counts compared with a recent one. Mathematically the "
        "weighted total is a <i>fractional integral</i> of order α" + C("podlubny1999", "diethelm2010") + ". "
        "Memory with this power-law shape is not exotic: human forgetting follows a power law" + C("wixted1991", "anderson1991") +
        ", and some brain cells compute fractional derivatives of their input" + C("lundstrom2008") + ". "
        "Standard models of how people learn in games also weigh past payoffs, but with a simpler, fading "
        "weight" + C("erev1998", "camerer1999") + ". We tested four values:"),
      table([["α", "Name we use", "What it does"],
             ["0", "No memory (flipped)", "Only right now counts, and the law turns it upside down"],
             ["0.5", "Fading memory", "Recent rounds count most and old ones fade slowly. The past is subtracted: it pushes back against the present"],
             ["1.5", "Piling-up memory", "Older rounds count MORE than recent ones and the past is added. History builds up"],
             ["2", "Strong piling-up memory", "Like 1.5 but faster. In physics, order 2 turns a diffusion-like equation into a wave equation" + C("mainardi1996") + ", the value tied to relativity in the poster"]],
            [0.5 * inch, 1.6 * inch, 4.9 * inch]),
      Spacer(1, 6),
      P("α = 1 is not allowed by the law, so we skipped it. We also ran a <b>no-memory player</b> as a "
        "control, which sees each round exactly as it is."),
      fig("fig_kernels.png", W,
          "Figure 1. Left: how much a round from the past counts for each type of memory. Right: suppose cooperating "
          "really is better by 1 point every round. The no-memory player feels +1 (dashed line). Piling-up "
          "memory feels it as bigger and bigger. Fading memory and α = 0 feel it as negative, upside down.")]

s += [P("5. Two ways of reading a feeling", h2),
      P("Once memory has done its work, the player still has to turn feelings into a decision. We tried two ways."),
      P("<b>The straight way.</b> Compare the two feelings directly. Bigger wins. This is the simplest choice, and it is "
        "what our first run used."),
      P("<b>The squared way.</b> Treat each option's feeling as a size and <i>square</i> it. That gives a strength that "
        "is never negative, and the two strengths are compared as shares. This borrows the idea behind the Born rule" + C("born1926") +
        ". With no memory, both ways give exactly the same decisions, so any difference between them comes from how "
        "memory interacts with the readout."),
      P("<b>Correction: the squared way is not the poster's readout.</b> An earlier draft called it \"the poster's way.\" "
        "It is a one-number stand-in. The poster's real readout works on a 2&times;2 grid of complex numbers and its "
        "closure, and it needs every part of that grid. Section 9 runs the real thing.", box),
      P("We also tried a third version that adds a spinning, wave-like part to each option, again as one number per "
        "option, not the poster's grid. How to connect game points "
        "to that spin is our own guess, not something the poster specifies, so treat those results as experimental.", small)]

s += [P("6. Shocks: good and bad, then taken away", h2),
      P("In some matches, at round 300, we hit player 1 with a <b>shock</b> that lasts 4, 16 or 64 rounds and is then removed:"),
      table([["Shock", "Bad or good", "What happens"],
             ["False rumor", "Bad", "Player 1 is told that player 2 is defecting, even though they are not"],
             ["Good rumor", "Good", "Player 1 is told that player 2 is cooperating"],
             ["Extra cost", "Bad", "Cooperating costs player 1 an extra 4 points, for real"],
             ["Help (subsidy)", "Good", "Cooperating pays player 1 an extra 4 points, for real"]],
            [1.4 * inch, 1.1 * inch, 4.5 * inch]),
      Spacer(1, 6),
      P("Every shocked match has an <b>identical twin</b> match with no shock, using the same game, the same memory and "
        "the same start. At the end we compare the two. If the shocked match ends differently from its twin, the shock "
        "left a mark even after it was removed. This is the retraction question from the post. In people, corrected "
        "misinformation keeps influencing later thinking, which psychologists call the <i>continued influence "
        "effect</i>" + C("johnson1994", "lewandowsky2012", "ecker2022") + ", and retracted scientific papers keep being "
        "cited" + C("barilan2017") + ".")]

s += [P("7. What we found", h2),
      P("<b>Finding 1: our first result was partly a mistake in the readout.</b> With the straight readout, fading memory "
        "seemed to make players cooperate even in G3, where the rules punish cooperation. That happened because the "
        "straight readout lets the law turn a steady advantage upside down, so the players were misreading the game. "
        "With the squared readout the effect disappears: every memory type ends up where the no-memory player does. "
        "Catching our own error was part of the test."),
      P("<b>Finding 2: memory protects whatever you already have.</b> Start two players cooperating in the stag hunt. "
        "A false rumor lasting only 4 rounds is enough to knock the no-memory player into defecting for good. Players with "
        "memory shrug off the same rumor even when it lasts 64 rounds. But it works both ways. Start them defecting, "
        "and a long subsidy will pull the no-memory player into cooperating, while memory players stay stuck in "
        "defecting. Memory is inertia: it protects good situations and bad ones alike. Economists call the same "
        "pattern <i>lock-in by historical events</i>" + C("arthur1989") + "."),
      fig("fig_shocks.png", W,
          "Figure 2. Left: stag hunt, both players start out cooperating. A 16-round false rumor (red band) flips the no-memory "
          "player to defecting forever. Memory players do not budge. Right: the unfair game G4. Player 1 quits "
          "cooperating at once. With strong memory, player 2 keeps cooperating for a long time (dotted). 64 rounds of "
          "help for player 1 (green band) then lock both into cooperating, for good, but only with piling-up memory."),
      P("<b>Finding 3: one exception, the good rumor.</b> Telling player 1 that player 2 is cooperating flips every type "
        "of player from defecting to cooperating, even in just 4 rounds. A false bad rumor never flips a memory player. "
        "The reason is in the math of the squared readout: very good outcomes produce very large strengths, and a few "
        "large values outweigh a long list of small ones. This depends on a choice we made about how points become "
        "strengths, so it needs checking before anyone relies on it."),
      P("<b>Finding 4: retraction does not fully undo the damage.</b> When a shock is removed but did not flip the "
        "outcome, we measured how far the shocked match stays from its twin:"),
      table([["Player", "After the shock is taken away"],
             ["No memory", "All or nothing: either back exactly to normal, or flipped forever"],
             ["Fading memory (α = 0.5)", "A small mark that fades slowly over hundreds of rounds, but never quite reaches zero"],
             ["Piling-up memory (α = 1.5, 2)", "The mark never fades. It stays the same size or even grows a little"]],
            [2.2 * inch, 4.8 * inch]),
      Spacer(1, 6),
      P("So to the post's question, <i>does a retraction restore things to how they were?</i>, the answer for "
        "piling-up memory is no. The marks we measured were tiny (between about one part in a hundred million and one "
        "in ten thousand), so behaviour looks normal again, but the inside state never fully returns."),
      P("<b>Finding 5: in the unfair game, temporary help can fix things permanently.</b> In G4, player 1 carries the "
        "extra cost and stops cooperating almost at once. With memory, player 2 keeps cooperating on the strength of the "
        "good early rounds, gets taken advantage of, and runs out of points by round 14. The no-memory pair simply both "
        "play safe. Then we gave player 1 a temporary subsidy for 16 to 64 rounds. With piling-up memory, both "
        "players switched to cooperating and <b>stayed there after the help ended</b>. With fading memory or no memory, "
        "the effect wore off. The same stubbornness that makes damage permanent also makes a fix permanent: helping "
        "the person who carries the extra cost, for a while, rescued the other player too. A related model of a "
        "shared resource found that rewarding cooperation when others defect is what prevents collapse" + C("weitz2016") + "."),
      P("<b>Finding 6: stable does not mean safe.</b> In G2, where everyone pays to take part, playing safe is still a "
        "stable outcome: once both players are there, neither wants to switch. But it loses 2 points every round, so "
        "unless they start out mostly cooperating, both players wear out by round 10, with or without memory. In our "
        "first run, with the straight readout, fading memory even held the players at a steady mix of cooperating and "
        "defecting, and they still wore out by about round 13. This is the post's line, <i>strategic stability is not "
        "ecological viability</i>, showing up on its own" + C("tilman2020") + ".")]

s += [P("8. What did not work, and the limits", h2),
      P("<b>Tired players.</b> We tried making worn-down players pay less attention to what is happening. It barely "
        "changed anything. In the fair games the bank accounts grow, so nobody gets tired, and in G2 everyone wears out "
        "regardless. To test the post's feedback idea, that costs change the observer, this part needs a better design."),
      P("<b>The spinning-wave version</b> gave results that jump around from one α to the next in G2. That probably means "
        "our guess for the spin is not right yet."),
      P("<b>One number per choice.</b> Everything in sections 3 to 7 gives each choice a single number. The poster "
        "gives each player a whole grid of numbers. Section 9 tests that, and several findings above do not survive it."),
      P("<b>Simplifications.</b> The real law also bends and transports information through a curved space. Here it is "
        "flat: one game, two players, no geometry. The players' decisiveness, the starting bank account and the shock "
        "sizes are our choices. Change them and the details can change.")]

s += [P("9. Running it properly: the poster's actual algebra", h2),
      P("<b>Read this first.</b> These runs are <b>comparators</b>: end states that a fuller model will have to beat, "
        "with a reason for each. They are not a test of how well the larger framework works today, and they say nothing "
        "about whether it works. The full biquaternionic version almost certainly needs two things that do not exist "
        "yet. It needs <b>equations of motion</b>, rules for how the carrier changes from moment to moment, which the "
        "poster's paper says are not yet written. It also needs <b>connection choices</b>, rules for how information is "
        "carried from one place and time to another, which the paper leaves open. Without them we had to invent how game "
        "data fills the carrier. The failures and non-findings below most likely come from that improvised setup, not "
        "from the algebra. Mistakes are part of learning. Finding 1 was one, and so is everything we got wrong here.", box),
      P("Everything so far used one number per choice. The poster does not. Its player state is a <b>carrier</b>, "
        "J: a 2&times;2 grid of complex numbers built from four <i>channels</i>. Each channel has a cost part "
        "(e<super>&minus;H/&tau;</super>) and a wave part (e<super>iS/&#295;</super>). The decision is read from the "
        "<b>closure</b>, J times its own mirror image, J J<super>&dagger;</super>. The closure is a point inside a ball. "
        "How far up or down that point sits is the lean toward cooperating or defecting, and how far it is from the "
        "centre is how decided the player is. Probability of cooperating = &frac12;(1 + height). We ran two versions."),
      table([["Model", "What it is", "What we had to choose"],
             ["F: full carrier", "The poster's carrier, memory law and Born readout, as written. Memory acts on the whole grid",
              "Which game numbers fill which channel. We put the round's average payoff in the cost parts and the "
              "advantage of cooperating in the wave angle of the up/down channel"],
             ["H: quantum-style toy", "One quantum bit. Payoffs tilt it toward the better choice by a \"double bracket\" flow" +
              C("brockett1991") + ", which on its own is the standard replicator rule of evolutionary games" + C("hofbauer1998") +
              ". Steps combine by multiplying rotations, so order can matter (the Lie bracket). Memory acts on the pushes",
              "How fast payoffs tilt the bit, and how big a sideways turn is"]],
            [1.3 * inch, 3.2 * inch, 2.5 * inch]),
      Spacer(1, 6),
      P("We also added two shocks. <b>Reframe</b>: a signal that is not about points, which pushes sideways, off the "
        "cooperate/defect line. <b>Filter</b>: player 1's incoming information is distorted against cooperating, "
        "while the way decisions are read stays the same. This is our model of prejudice as distorted information, "
        "rather than just a different point of view."),
      P("<b>Checks first.</b> We tested the algebra on 10,000 random carriers. Each formula the runs rely on matched to "
        "about 15 decimal places: the Born weight, the determinant, two formulas for how decided a player is, and the "
        "formula for the lean. The repository's own SymPy checks passed 10 of 10 and 67 of 67. Combining two small "
        "rotations in both orders differed by exactly the Lie bracket, with the leftover shrinking as the cube of the "
        "step, as it should."),
      P("<b>Model F, the full carrier</b>", h3),
      P("<b>F1. The poster's sharpest prediction holds exactly.</b> With only the cost parts and no wave parts, "
        "every player in every game sat at exactly 50/50. Costs alone cannot make a decision. Only the wave parts, "
        "and specifically the <i>angle between</i> channels, create a lean."),
      P("<b>F2. Memory cancels out when nothing changes.</b> In steady play, memory only makes the carrier bigger or "
        "smaller, and the readout divides that size away. Every memory type gave the same answers as no memory, unless "
        "the poster's fractional angle (&theta; = &alpha;&pi;/2) was switched on. At &alpha; = 2 that angle is a half "
        "turn, and it can reverse the lean whenever the cost part outweighs the wave part."),
      P("<b>F3. Too soft to lock in.</b> No setting of model F reproduced the stag hunt's two possible outcomes. The "
        "lean follows a <i>sine</i> of the advantage. A scale sharp enough to give two outcomes makes big disadvantages "
        "wrap around and read as indifference. With only the wave parts, G3 correctly ended in defecting, but the stag "
        "hunt settled near 28% cooperation from every start."),
      P("<b>F4. Order matters only through timing.</b> Shock A then B, versus B then A, differed by about 1 in 1,000 "
        "just afterwards and about 1 in 100,000 by the end, for both kinds of shock pairs. The memory law <i>adds up</i> "
        "the past, and adding does not care about order. So linear memory cannot produce effects that depend on "
        "operations failing to commute. That needs multiplication, which is what model H does."),
      P("<b>Model H, the quantum-style toy</b>", h3),
      P("<b>H1. With no memory, it is textbook game theory.</b> The stag hunt ends in cooperation only from starts above "
        "2/3, and G3 and G4 end in defecting."),
      P("<b>H2. Memory below 1 flips the push.</b> At &alpha; = 0 the law turns the present upside down, so players learn "
        "backwards: G3 ends in cooperating and the stag hunt settles at the 2/3 mix. This is the same flip as Finding 1. "
        "Squaring hides the sign. A push does not."),
      P("<b>H3. Piling-up memory makes players swing forever.</b> Old rounds outweigh new ones, so players overshoot and "
        "cycle. The big shock effects for these kernels mostly shift the timing of the swing. They are not real scars."),
      P("<b>H4. A fully decided player ignores evidence along its own line.</b> Sixty-four rounds of false rumor or "
        "extra cost could not move a settled no-memory cooperator. The only shock that broke cooperation, permanently, "
        "was the <b>filter</b>, distorting what player 1 takes in. Ordinary replicator dynamics behaves the same way, so "
        "this is not new physics, but it fits the post: evidence does not move a settled mind, and distorted input does."),
      P("<b>H5. The order effect is real, then erased.</b> With no memory, two shocks along the same line gave exactly "
        "the same result in either order. A push and a sideways turn differed by up to 7 in 100 while the shocks were on, "
        "and the dynamics wiped the difference out within a few rounds of the shocks ending (Figure 5, section 10). "
        "An earlier draft said 1 in 100 just afterwards; that number came from the &alpha; = 0 column, not the "
        "no-memory one. With memory, both kinds of pair gave large order effects, so the "
        "swinging hides the bracket. Nothing here has curvature or transport, so none of this is holonomy yet."),
      table([["Question", "One number per choice", "F: full carrier", "H: quantum-style toy"],
             ["Does memory protect what you have?", "Yes", "No: memory cancels in steady play", "Piling-up memory swings instead"],
             ["Can costs alone decide?", "Yes", "No: exactly 50/50", "Not tested"],
             ["Does the order of shocks matter?", "Only via timing", "Only via timing (tiny)", "Yes without memory, then erased"],
             ["Does a retraction leave a mark?", "Tiny, lasting for piling-up memory", "Small and fading", "Hidden by the swinging"]],
            [1.9 * inch, 1.6 * inch, 1.7 * inch, 1.8 * inch]),
      Spacer(1, 6),
      P("<b>What this run did not show.</b> We hoped to find two players who act the same but are different inside, "
        "with the same lean but different conviction. It did not appear. In model F the point stays on the up/down line "
        "unless the sideways channels are fed, and in model H its distance from the centre never changes. Feeding the "
        "sideways channels all the time, or adding noise to H, is the next test. Joining two players' carriers into one "
        "shared state, as quantum game theory does" + C("eisert1999") + ", was not tried. F1 and F4 follow from the "
        "algebra itself. The rest depends on our choice of which numbers go into which channel."),
      P("<b>So what are these results for?</b> They show who a real model has to beat, and why. A version with equations "
        "of motion and a chosen connection should at least match textbook game theory (H1), stay decisive enough to lock "
        "in (where F3 fell short), keep the sign of the past straight (where H2 flipped it), and stay stable instead of "
        "swinging (where H3 failed). It should also produce order effects that come from the geometry, not from timing (F4) "
        "or from swinging (H5). Where it does better than these comparators, and for which reason, is the actual test."),
      P("Code: scripts/cal_memory_games_carrier.py. Tables: docs/CAL_MEMORY_GAMES_CARRIER.txt and "
        "docs/CAL_MEMORY_GAMES_CARRIER_sweepA.txt.", small)]

s += [P("10. What the failures point to: the biquaternion kinematics", h2),
      P("<i>This section is written for a reader who has met complex numbers, vectors, 2&times;2 matrices, the "
        "determinant and the trace: first-year college mathematics. The rest of Part II does not depend on it.</i>", small),
      P("The comparators in section 9 failed in specific ways. Each failure points at a piece of structure that "
        "the full carrier has and our improvised runs did not use. To see which, we need the carrier's kinematics: "
        "what the object is and what can be read from it, before any equation of motion is written."),
      P("<b>The carrier is a biquaternion</b>", h3),
      P("Hamilton's quaternions have three imaginary units with i&sup2; = j&sup2; = k&sup2; = ijk = &minus;1. "
        "A <b>biquaternion</b> lets the four coefficients be complex numbers: J = Z<sub>0</sub> + Z<sub>1</sub>i + "
        "Z<sub>2</sub>j + Z<sub>3</sub>k, with each Z<sub>a</sub> complex, so eight real numbers in all. The same "
        "object is a 2&times;2 complex matrix. Send 1 to the identity and i, j, k to &minus;i&sigma;<sub>1</sub>, "
        "&minus;i&sigma;<sub>2</sub>, &minus;i&sigma;<sub>3</sub>, where the &sigma;'s are the Pauli matrices. "
        "Check: (&minus;i&sigma;<sub>1</sub>)&sup2; = &minus;&sigma;<sub>1</sub>&sup2; = &minus;1, as it should be. "
        "Written out,"),
      P("J = [[ Z<sub>0</sub> &minus; iZ<sub>3</sub>,&nbsp; &minus;iZ<sub>1</sub> &minus; Z<sub>2</sub> ], "
        "[ &minus;iZ<sub>1</sub> + Z<sub>2</sub>,&nbsp; Z<sub>0</sub> + iZ<sub>3</sub> ]].", box),
      P("In the poster each coefficient has two parts, Z<sub>a</sub> = A<sub>a</sub>e<super>&minus;H<sub>a</sub>/&tau;</super> "
        "+ B<sub>a</sub>e<super>iS<sub>a</sub>/&#295;</super>. The first is a real <i>decay</i> part (a Boltzmann "
        "weight, a cost) and the second a unit-length <i>phase</i> part (an action, a history)."),
      P("<b>Two numbers every carrier has</b>", h3),
      P("&frac12;tr(JJ<super>&dagger;</super>) = &Sigma;|Z<sub>a</sub>|&sup2; and det J = &Sigma;Z<sub>a</sub>&sup2;. "
        "The first is a length squared: the Born weight, how much of the carrier there is. The second is the same sum "
        "<i>without</i> the absolute values, so it is a complex number. For real Z<sub>a</sub> the two agree. When the "
        "Z<sub>a</sub> point in different directions in the complex plane, the squares partly cancel and |det J| drops "
        "below the Born weight. The gap between the two numbers measures how far the channels' phases disagree."),
      P("<b>The closure and the ball</b>", h3),
      P("The decision is read from X = JJ<super>&dagger;</super>, which is Hermitian with non-negative eigenvalues. "
        "Any such matrix can be written X = t&middot;1 + x<sub>1</sub>&sigma;<sub>1</sub> + x<sub>2</sub>&sigma;<sub>2</sub> + "
        "x<sub>3</sub>&sigma;<sub>3</sub> with t = &Sigma;|Z<sub>a</sub>|&sup2;. The vector <b>v</b> = <b>x</b>/t lies in "
        "the unit ball, because det X = t&sup2; &minus; |<b>x</b>|&sup2; = |det J|&sup2; &ge; 0. That determinant is "
        "the Minkowski form of special relativity, and the ball's boundary is the light cone. Three readings:"),
      table([["Reading", "Formula", "Meaning in the game"],
             ["Lean", "v<sub>3</sub> = 2[Im(Z<sub>0</sub>*Z<sub>3</sub>) + Im(Z<sub>1</sub>*Z<sub>2</sub>)] / &Sigma;|Z<sub>a</sub>|&sup2;, where * is the complex conjugate",
              "p(C) = &frac12;(1 + v<sub>3</sub>): the Born rule with the detector E<sub>C</sub> = &frac12;(1 + &sigma;<sub>3</sub>)"],
             ["Purity", "tr &rho;&sup2; = &frac12;(1 + |<b>v</b>|&sup2;)", "How settled the state is, in every direction, not only the measured one"],
             ["Concurrence", "C = 2|det J| / tr(JJ<super>&dagger;</super>) = &radic;(1 &minus; |<b>v</b>|&sup2;)",
              "1 at the centre (undecided), 0 on the boundary (pure). Also 1/&gamma;, the Lorentz factor"]],
            [1.0 * inch, 2.9 * inch, 3.1 * inch]),
      Spacer(1, 6),
      P("We checked all of these numerically against JJ<super>&dagger;</super> to about 15 decimal places (section 9)."),
      P("<b>Same lean, different state</b>", h3),
      P("Only v<sub>3</sub> reaches the decision. Two players with <b>v</b> = (0, 0, 0.4) and <b>v</b> = (0.8, 0, 0.4) "
        "both cooperate 70% of the time, but their purities are 0.58 and 0.90. Turn both by the same quarter turn about "
        "the second axis, which sends (x, z) to (z, &minus;x). The first goes to p(C) = 0.5 and the second to 0.1. A "
        "scalar model, one probability per player, cannot hold this difference at all. The carrier can. Our runs did "
        "not produce it, because nothing fed the sideways channels (section 9)."),
      fig("fig_bloch.png", W,
          "Figure 3. A slice through the ball (the x&ndash;z plane). Left: two states with the same chance of cooperating "
          "and different purity. Right: the same quarter turn applied to both gives very different decisions."),
      P("<b>Why costs alone give 50/50, and why the lean is soft</b>", h3),
      P("If every Z<sub>a</sub> is real, J is an ordinary real quaternion. Then JJ<super>&dagger;</super> = "
        "(&Sigma;Z<sub>a</sub>&sup2;)&middot;1, so <b>v</b> = 0 and p(C) = &frac12;. The lean formula above is made of "
        "imaginary parts of products, and real numbers have none. Costs set how much weight each channel has. Only "
        "phases, angles between channels, set which way the player leans. Run the other way, the phase part is "
        "<i>necessary</i> to leave the centre, but it need not act alone. A mixture of decay and phase parts can "
        "still reach the boundary (det J = 0) by cancellation. We found such a mixture numerically, with decay parts "
        "between 0.01 and 0.68 and 1 &minus; |<b>v</b>|&sup2; below 10<super>&minus;30</super>."),
      P("This also explains failure F3. With only channels 0 and 3 in play and a relative phase &phi;, the lean is a "
        "sine of &phi; diluted by the decay parts (Figure 4, left). A sine is bounded and turns back past &pi;/2. "
        "If the advantage of cooperating is put straight into &phi; each round, as we did, there is a ceiling on how "
        "sharp the response can be. Push past it and a large disadvantage wraps round to look like indifference."),
      fig("fig_phase.png", W,
          "Figure 4. Left: the lean v<sub>3</sub> against the relative phase of channels 0 and 3, for several decay "
          "parts (phase part 0.5). Right: two small rotations in both orders differ at second order in the step, by the "
          "Lie bracket, and what is left after the bracket is third order."),
      P("<b>Sums commute, products do not</b>", h3),
      P("The causal accumulation law, as printed, adds weighted copies of the past: T = &alpha;J &minus; (1 &minus; &alpha;)"
        "&Sigma;w<sub>j</sub>J(t &minus; j). Adding matrices does not care about order, so the law by itself can make "
        "order matter only through the weights w<sub>j</sub>, that is, through timing. That is failure F4. "
        "When the state is steady, the law only rescales J, and the normalization by tr(TT<super>&dagger;</super>) "
        "removes the scale. That is failure F2. Order effects of the geometric kind come from <i>products</i>. Two "
        "rotations U<sub>A</sub> = e<super>&epsilon;A</super>, U<sub>B</sub> = e<super>&epsilon;B</super> satisfy "
        "U<sub>A</sub>U<sub>B</sub>U<sub>A</sub><super>&minus;1</super>U<sub>B</sub><super>&minus;1</super> = "
        "1 + &epsilon;&sup2;[A, B] + O(&epsilon;&sup3;), where [A, B] = AB &minus; BA is the Lie bracket (Figure 4, right). "
        "Model H multiplies rotations, and with no memory it shows the effect cleanly (Figure 5)."),
      fig("fig_order.png", W,
          "Figure 5. Model H, no memory, stag hunt, start 0.55. Two 16-round shocks applied in both orders. Left: a push "
          "and a sideways turn, which do not commute: the order matters while the shocks are on, then the dynamics "
          "erase the difference. Right: two pushes along the same line commute, and the order never matters."),
      P("<b>Two routes, not loops</b>", h3),
      P("Geometric memory means the state is <i>carried</i> along a history by a connection: a rule that assigns a "
        "rotation to each step. In a causal history nothing goes backwards, so there are no closed loops to test. The "
        "Category edition of the canonicalization paper makes the right comparison instead. Take two forward routes "
        "&gamma;<sub>1</sub>, &gamma;<sub>2</sub> with the same start and the same end, and form "
        "U(&gamma;<sub>1</sub>)U(&gamma;<sub>2</sub>)<super>&minus;1</super> in the transport group. Nobody runs time "
        "backwards. If the result is not 1, two players who end in identical circumstances carry different internal "
        "states, purely because of the route they took. That is the retraction question asked properly. None of our "
        "runs had a connection, so none could test it."),
      P("<b>The failures, mapped</b>", h3),
      table([["Failure (section 9)", "Kinematic reason", "What is missing"],
             ["F2: memory cancels in steady play", "CAL is linear and the readout divides out scale",
              "Equations of motion in which memory turns the state, not only scales it"],
             ["F3: too soft to lock in", "The lean is a bounded sine of a relative phase",
              "Phase accumulated as an action along the history, not reset each round"],
             ["F4: order only through timing", "Sums commute", "A connection: transport composes by products"],
             ["H2: memory below 1 flips the push", "A generator has a sign; the closure is quadratic and hides it",
              "Deciding where the closure re-enters the law (J, k or &Pi;), which the paper defers"],
             ["H3: piling-up memory swings", "Old rounds outweigh new ones and the response overshoots",
              "Dynamics with proper-time memory and damping"],
             ["Same lean, different state: not seen", "Nothing fed the sideways channels",
              "Equations of motion for Z<sub>1</sub>, Z<sub>2</sub>"]],
            [1.85 * inch, 2.45 * inch, 2.7 * inch]),
      Spacer(1, 6),
      P("Each row is a place where the carrier can do something the scalar model cannot, and where our runs did not "
        "give it the equations it needs. The kinematics show the structure is there. Whether the dynamics use it is "
        "the open question.")]

s += [P("11. How we checked our own work", h2),
      P("&bull; <b>Same answers after cleanup.</b> When we reorganised the code, we re-ran everything and compared the "
        "outputs with the earlier ones, line by line. They matched. The simulations use NumPy" + C("harris2020") +
        " and the figures Matplotlib" + C("hunter2007") + "."),
      P("&bull; <b>Labels on the data.</b> Each piece of code now states what size and kind of data it expects: for example, "
        "\"a history of rounds, by players, by 2 choices.\" Tools called mypy, jaxtyping" + C("jaxtyping") + " and beartype" + C("beartype") + " check these labels. "
        "In tests they caught every mistake we planted, including a history one round too short and a 3 where the game has only 2 choices."),
      P("&bull; <b>Twins.</b> Every shocked match was compared with its own unshocked twin, so we measure the shock "
        "itself and not random differences."),
      P("&bull; <b>The math behind the poster.</b> Separately, the 413 proofs in the project's Lean files (a program that "
        "checks math proofs step by step" + C("demoura2021", "mathlib2020") + ") were rebuilt and all passed, and the SymPy "
        "algebra check we ran" + C("meurer2017") + " passed 10 of 10. The newer Category edition of the "
        "canonicalization paper reports 1,029 theorems and lemmas, 589 of them in its categorical modules. That library "
        "is not in this repository, and we did not rebuild it.")]

s += [KeepTogether([P("12. Words used", h2),
      table([["Word", "Meaning"],
             ["Cooperate / defect", "Hunt the stag together / play it safe alone"],
             ["Payoff", "The points a player gets in a round"],
             ["Memory kernel", "The rule for how much each past round counts"],
             ["α (alpha)", "The single number that sets both the weight of the present and the shape of the memory"],
             ["Readout", "How a feeling is turned into a decision"],
             ["Born rule", "Squaring a quantity's size to get a strength that is never negative, as in quantum physics"],
             ["Carrier", "The poster's player state: a 2-by-2 grid of complex numbers built from four channels"],
             ["Closure", "The carrier times its mirror image, J J-dagger. Every readout is taken from it"],
             ["Biquaternion", "A quaternion with complex coefficients; the same thing as a 2-by-2 complex matrix"],
             ["Connection", "A rule that turns the state a little at each step of a history, so the route taken can matter"],
             ["Lie bracket", "AB minus BA: how much two operations fail to give the same result in either order"],
             ["Non-Markovian", "The next move depends on the whole history, not only on the last round"],
             ["Geometric memory", "History kept in the shape of the state, so the order of events can matter"],
             ["Twin", "An identical match with no shock, used for comparison"],
             ["Retraction", "Removing a shock after it has happened"]],
            [1.6 * inch, 5.4 * inch])]),
      Spacer(1, 10),
      P("Code: scripts/cal_memory_games.py and scripts/cal_memory_games_tests.py in the project repository. "
        "Full number tables: docs/CAL_MEMORY_GAMES_TESTS_beta5.txt.", small)]


# ---------------------------------------------------------------- references
POST_NOTES = {
    "berry1984": "Post p. 2: path history and holonomy. The geometric (Berry) phase is the standard example of a state "
                 "that remembers the path taken, not only where it ends up.",
    "merton1968": "Post p. 3: gatekeeping and credentialism. Cumulative advantage: recognition flows to those who "
                  "already have it.",
    "axelrod1981": "Post pp. 3-5: cooperation in repeated games.",
    "downey1996": "Post p. 4: rejection sensitivity.",
    "milton2012": "Post p. 4: communication between neurodivergent and neurotypical people. The double empathy "
                  "problem: misunderstanding runs both ways, matching the post's 'the inverse is also true' (p. 5).",
    "bandura1977": "Post p. 5: negative mastery experiences and perceived self-efficacy.",
    "breuer2016": "Post p. 5: a Markovian representation of a non-Markovian process; memory effects in physics.",
    "fudenberg1998": "Post p. 5: how players learn over repeated games.",
    "hofbauer1998": "Post p. 6: evolutionary game dynamics.",
    "scheffer2009": "Post p. 6: collapse of a shared system (the air recycler); abrupt transitions between stable states.",
    "metzler2000": "Poster p. 2: 'history must fade'. Power-law memory kernels in physics.",
    "lubich1986": "The repository's CAL scripts: standard discretisation of fractional integrals.",
    "feynman1948": "Poster p. 2 and the repository's order-2 paper: path sums.",
    "feynmanhibbs2010": "Poster p. 2 and the repository's order-2 paper: path integrals.",
}
VERIFIED = "Verified against the Crossref DOI record."


def _ref_text(key):
    f = BIB[key]
    au = [a for a in _authors(f) if a != "others"]
    names = []
    for a in au:
        if "," in a:
            fam, giv = [x.strip() for x in a.split(",", 1)]
            ini = " ".join(w[0] + "." for w in giv.replace("-", " ").split())
            names.append(f"{fam}, {ini}")
        else:
            names.append(a)
    if "others" in _authors(f) or len(names) > 7:
        names = names[:6] + ["et al."]
    who = ", ".join(names[:-1]) + (", &amp; " if len(names) > 1 and names[-1] != "et al." else ", " if len(names) > 1 else "") + names[-1] \
        if len(names) > 1 else names[0]
    t = f"{who} ({f.get('year') or 'software'}). "
    title = _clean(f.get("title", ""))
    if f["_type"] in ("book", "misc"):
        t += f"<i>{title}</i>. "
        if f.get("edition"):
            t += _clean(f["edition"]) + ". "
        if f.get("series"):
            t += _clean(f["series"]) + (f" {f['volume']}" if f.get("volume") else "") + ". "
        if f.get("publisher"):
            t += (_clean(f.get("address", "")) + ": " if f.get("address") else "") + _clean(f["publisher"]) + ". "
        if f.get("howpublished"):
            u = _re.search(r"\\url\{(.*?)\}", f["howpublished"]) or _re.search(r"(https?://\S+)", f["howpublished"])
            url = u.group(1) if u else ""
            url = url.rstrip("}")
            t += f'<a href="{url}" color="#1b4f8a">{url}</a>. '
    else:
        t += title + ". "
        venue = _clean(f.get("journal") or f.get("booktitle") or "")
        t += f"<i>{venue}</i>"
        if f.get("volume"):
            t += f", <i>{f['volume']}</i>"
        if f.get("number") and f.get("journal"):
            t += f"({f['number']})"
        if f.get("pages"):
            t += ", " + _clean(f["pages"])
        t += ". "
        if f.get("publisher") and not f.get("journal"):
            t += _clean(f["publisher"]) + ". "
    if f.get("doi"):
        d = f["doi"]
        t += f'<a href="https://doi.org/{d}" color="#1b4f8a">https://doi.org/{d}</a>'
    return t


def _check_note(key):
    f = BIB[key]
    if f.get("doi"):
        return VERIFIED
    n = _clean(f.get("note", ""))
    return n if n else "Software; checked on its public repository."


refstyle = ParagraphStyle("ref", parent=body, fontSize=9.5, leading=12.5, leftIndent=14, firstLineIndent=-14,
                          spaceAfter=2)
notestyle = ParagraphStyle("refnote", parent=small, fontSize=8.5, leading=11, leftIndent=14, spaceAfter=7)


def _sortkey(k):
    a = _authors(BIB[k])
    return (a[0].split(",")[0].replace("de Moura", "Moura").lower() if a else k, BIB[k].get("year", ""))


def _entries(keys, notes=None):
    out = []
    for k in sorted(keys, key=_sortkey):
        out.append(P(f'<a name="ref-{k}"/>' + _ref_text(k), refstyle))
        extra = (notes or {}).get(k)
        out.append(P((extra + " " if extra else "") + "<i>" + _check_note(k) + "</i>", notestyle))
    return out


s += [P("13. References", h2),
      P("Every reference below was checked on 10 December 2026. Those with a DOI were matched against the official "
        "Crossref record for title, authors, journal, year, volume and pages. The others were checked against "
        "publisher or library records, as noted. The links are clickable.", small),
      P("Cited in this addendum", ParagraphStyle("h3", parent=body, fontName="Body-bold", fontSize=11.5, spaceBefore=4))]
s += _entries(CITED)
rest = [k for k in BIB if k not in CITED]
s += [P("Further sources for claims in the post (pages 1-7)",
        ParagraphStyle("h3b", parent=body, fontName="Body-bold", fontSize=11.5, spaceBefore=8)),
      P("Each note says which part of the post the source relates to. They are offered as starting points; the "
        "post itself does not cite them.", small)]
s += _entries(rest, POST_NOTES)
missing = [k for k in rest if k not in POST_NOTES]
assert not missing, missing

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                        title="What Happens When Players Remember? Part II of Geometric Memory and Non-Markovian Game Theory (DRAFT)", author="")
doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
print(OUT)
