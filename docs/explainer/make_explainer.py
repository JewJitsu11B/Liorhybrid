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
h2 = ParagraphStyle("h2", parent=body, fontName="Body-bold", fontSize=14, leading=18, spaceBefore=10, spaceAfter=5)
sub = ParagraphStyle("sub", parent=body, fontName="Body-italic", fontSize=11.5, textColor=colors.HexColor("#333333"))
box = ParagraphStyle("box", parent=body, backColor=colors.HexColor("#f3f1ea"), borderPadding=7,
                     borderColor=colors.HexColor("#c9c2ad"), borderWidth=0.6, spaceBefore=6, spaceAfter=12)
cell = ParagraphStyle("cell", parent=body, fontSize=9.5, leading=12, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Body-bold")
cap = ParagraphStyle("cap", parent=small, alignment=TA_CENTER, spaceAfter=10)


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
                      "Memory games: what we tested (draft, not for citation)")
    c.drawCentredString(letter[0] / 2, 0.5 * inch, str(doc.page + PAGE_OFFSET))
    c.setFillColor(colors.Color(0.75, 0.2, 0.15, alpha=0.06))
    c.setFont("Body-bold", 110)
    c.translate(letter[0] / 2, letter[1] / 2)
    c.rotate(40)
    c.drawCentredString(0, -30, "DRAFT")
    c.restoreState()


W = 7.0 * inch
s = []
s += [P(("Addendum: " if ADDENDUM else "") + "What Happens When Players Remember?", h1),
      P("Testing the memory kernel on the games " + ("above" if ADDENDUM else "from <i>Rigorous Curiosity</i>"), sub),
      P("<b>DRAFT.</b> Results and wording may change. Written so that a curious 15-year-old can follow "
        "every step.", small), Spacer(1, 8)]

s += [P("1. The question", h2),
      P(("The post above" if ADDENDUM else "The post") + " asks a simple-sounding question. When people play the same kind of game over and over, "
        "they carry their past into each new round. Does that memory help them cooperate, or does it trap "
        "them? And if something bad happens and is later taken back, like a false rumor that gets "
        "retracted, do things go back to the way they were?"),
      P("We tested this with a computer. Two simulated players play a game 1,000 times in a row, and we "
        "change how they remember. We ran thousands of these matches side by side and compared them.")]

s += [P("2. The game: the stag hunt", h2),
      P("Two hunters each choose. They can <b>cooperate</b> and hunt a stag together, which is a big prize but "
        "only works if both show up. Or they can <b>defect</b> and hunt a rabbit alone, which is a small prize but "
        "safe. The numbers are points. The first number is what player 1 gets, the second what player 2 gets."),
      table([["", "Player 2 cooperates", "Player 2 defects"],
             ["Player 1 cooperates", "(5, 5)  both win big", "(-2, 3)  player 1 is let down"],
             ["Player 1 defects", "(3, -2)  player 2 is let down", "(2, 2)  both play it safe"]],
            [1.6 * inch, 2.4 * inch, 2.4 * inch]),
      Spacer(1, 6),
      P("Cooperating together is best for everyone, but it is risky: if you cooperate and the other "
        "person does not, you lose. So there are two stable outcomes: everyone cooperates, or everyone plays safe."),
      P("The post changes the costs to make three more versions. We tested all four:"),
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
        "real people are a little unpredictable. A setting called <b>decisiveness</b> controls how hard they lean. "
        "We used two values. At the low one, players were so random that nobody could hold on to cooperation "
        "even without any memory, so the main results use the higher one."),
      P("Each player also has a <b>bank account</b>, which starts at 20 points. Every round, the points they actually earn "
        "are added. If it reaches zero, that player is <b>worn out</b>. This tests the post's point that a situation can "
        "be stable and still slowly destroy the people in it.")]

s += [P("4. Memory: the heart of the test", h2),
      P("The poster's main equation, the <i>causal accumulation law</i>, says how the past mixes with the present. "
        "In plain words:"),
      P("<b>what a choice feels like</b> = α × (how good it is right now) − (1 − α) × (a weighted total of how good it was "
        "in the past)", box),
      P("One number, <b>α</b> (alpha), controls two things at once: how much the present counts, and the "
        "<i>shape</i> of the memory, meaning how much an old round counts compared with a recent one. We tested four values:"),
      table([["α", "Name we use", "What it does"],
             ["0", "No memory (flipped)", "Only right now counts, and the law turns it upside down"],
             ["0.5", "Fading memory", "Recent rounds count most and old ones fade slowly. The past is subtracted: it pushes back against the present"],
             ["1.5", "Piling-up memory", "Older rounds count MORE than recent ones and the past is added. History builds up"],
             ["2", "Strong piling-up memory", "Like 1.5 but faster. In the physics this is the value tied to relativity"]],
            [0.5 * inch, 1.6 * inch, 4.9 * inch]),
      Spacer(1, 6),
      P("α = 1 is not allowed by the law, so we skipped it. We also ran a <b>no-memory player</b> as a "
        "control, which sees each round exactly as it is."),
      fig("fig_kernels.png", W,
          "Left: how much a round from the past counts for each type of memory. Right: suppose cooperating "
          "really is better by 1 point every round. The no-memory player feels +1 (dashed line). Piling-up "
          "memory feels it as bigger and bigger. Fading memory and α = 0 feel it as negative, upside down.")]

s += [P("5. Two ways of reading a feeling", h2),
      P("Once memory has done its work, the player still has to turn feelings into a decision. We tried two ways."),
      P("<b>The straight way.</b> Compare the two feelings directly. Bigger wins. This is the simplest choice, and it is "
        "what our first run used."),
      P("<b>The poster's way.</b> The poster describes each option as a kind of wave-like quantity and reads it out by "
        "<i>squaring</i> its size. That gives a strength that is never negative, and the two strengths are compared as "
        "shares. Physicists call this the Born rule. With no memory, both ways give exactly the same decisions, so any "
        "difference between them comes from how memory interacts with the readout."),
      P("We also tried a third version that adds a spinning, wave-like part to each option. How to connect game points "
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
        "left a mark even after it was removed. This is the retraction question from the post.")]

s += [P("7. What we found", h2),
      P("<b>Finding 1: our first result was partly a mistake in the readout.</b> With the straight readout, fading memory "
        "seemed to make players cooperate even in G3, where the rules punish cooperation. That happened because the "
        "straight readout lets the law turn a steady advantage upside down, so the players were misreading the game. "
        "With the poster's readout the effect disappears: every memory type ends up where the no-memory player does. "
        "Catching our own error was part of the test."),
      P("<b>Finding 2: memory protects whatever you already have.</b> Start two players cooperating in the stag hunt. "
        "A false rumor lasting only 4 rounds is enough to knock the no-memory player into defecting for good. Players with "
        "memory shrug off the same rumor even when it lasts 64 rounds. But it works both ways. Start them defecting, "
        "and a long subsidy will pull the no-memory player into cooperating, while memory players stay stuck in "
        "defecting. Memory is inertia: it protects good situations and bad ones alike."),
      fig("fig_shocks.png", W,
          "Left: stag hunt, both players start out cooperating. A 16-round false rumor (red band) flips the no-memory "
          "player to defecting forever. Memory players do not budge. Right: the unfair game G4. Player 1 quits "
          "cooperating at once. With strong memory, player 2 keeps cooperating for a long time (dotted). 64 rounds of "
          "help for player 1 (green band) then lock both into cooperating, for good, but only with piling-up memory."),
      P("<b>Finding 3: one exception, the good rumor.</b> Telling player 1 that player 2 is cooperating flips every type "
        "of player from defecting to cooperating, even in just 4 rounds. A false bad rumor never flips a memory player. "
        "The reason is in the math of the poster's readout: very good outcomes produce very large strengths, and a few "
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
        "the person who carries the extra cost, for a while, rescued the other player too."),
      P("<b>Finding 6: stable does not mean safe.</b> In G2, where everyone pays to take part, playing safe is still a "
        "stable outcome: once both players are there, neither wants to switch. But it loses 2 points every round, so "
        "unless they start out mostly cooperating, both players wear out by round 10, with or without memory. In our "
        "first run, with the straight readout, fading memory even held the players at a steady mix of cooperating and "
        "defecting, and they still wore out by about round 13. This is the post's line, <i>strategic stability is not "
        "ecological viability</i>, showing up on its own.")]

s += [P("8. What did not work, and the limits", h2),
      P("<b>Tired players.</b> We tried making worn-down players pay less attention to what is happening. It barely "
        "changed anything. In the fair games the bank accounts grow, so nobody gets tired, and in G2 everyone wears out "
        "regardless. To test the post's feedback idea, that costs change the observer, this part needs a better design."),
      P("<b>The spinning-wave version</b> gave results that jump around from one α to the next in G2. That probably means "
        "our guess for the spin is not right yet."),
      P("<b>Simplifications.</b> The real law also bends and transports information through a curved space. Here it is "
        "flat: one game, two players, no geometry. The players' decisiveness, the starting bank account and the shock "
        "sizes are our choices. Change them and the details can change.")]

s += [P("9. How we checked our own work", h2),
      P("&bull; <b>Same answers after cleanup.</b> When we reorganised the code, we re-ran everything and compared the "
        "outputs with the earlier ones, line by line. They matched."),
      P("&bull; <b>Labels on the data.</b> Each piece of code now states what size and kind of data it expects: for example, "
        "\"a history of rounds, by players, by 2 choices.\" Tools called mypy, jaxtyping and beartype check these labels. "
        "In tests they caught every mistake we planted, including a history one round too short and a 3 where the game has only 2 choices."),
      P("&bull; <b>Twins.</b> Every shocked match was compared with its own unshocked twin, so we measure the shock "
        "itself and not random differences."),
      P("&bull; <b>The math behind the poster.</b> Separately, the 413 proofs in the project's Lean files (a program that "
        "checks math proofs step by step) were rebuilt and all passed, and the SymPy algebra check we ran passed 10 of 10.")]

s += [KeepTogether([P("10. Words used", h2),
      table([["Word", "Meaning"],
             ["Cooperate / defect", "Hunt the stag together / play it safe alone"],
             ["Payoff", "The points a player gets in a round"],
             ["Memory kernel", "The rule for how much each past round counts"],
             ["α (alpha)", "The single number that sets both the weight of the present and the shape of the memory"],
             ["Readout", "How a feeling is turned into a decision"],
             ["Born rule", "Squaring a quantity's size to get a strength that is never negative, as in quantum physics"],
             ["Twin", "An identical match with no shock, used for comparison"],
             ["Retraction", "Removing a shock after it has happened"]],
            [1.6 * inch, 5.4 * inch])]),
      Spacer(1, 10),
      P("Code: scripts/cal_memory_games.py and scripts/cal_memory_games_tests.py in the project repository. "
        "Full number tables: docs/CAL_MEMORY_GAMES_TESTS_beta5.txt.", small)]

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                        title="Memory games: what we tested (DRAFT)", author="")
doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
print(OUT)
