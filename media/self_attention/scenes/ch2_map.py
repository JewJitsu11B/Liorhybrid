"""Chapter 2. The map of architectures: one table, four questions, one row per family."""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (DOWN, LEFT, UP, FadeIn, FadeOut, Line, ManimColor, Rectangle, SurroundingRectangle,
                   Text, VGroup)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from narrated import Beat, NarratedScene  # noqa: E402
from palette import BLUE, BUTTER, DIM, FG, PEACH, SAGE  # noqa: E402

FONT = "DejaVu Sans"
COLS = [2.5, 2.55, 3.05, 2.75, 2.55]
X0 = -6.85
ROW_H = 0.56
TOP = 2.75

HEAD = ["family", "memory", "carries the past", "score", "steps commute?"]
ROWS = [
    ("Transformer LLM", "cache of tokens, grows", "mask + RoPE on a line", "scalar q·k", "yes: abelian"),
    ("JEPA", "none: predicts embeddings", "predictor network", "distance in embedding space", "separate axis"),
    ("S4, Mamba", "fixed-size state", "h ← A h + B x", "readout C h", "yes: A diagonal"),
    ("DeltaNet, RWKV-7", "fixed matrix state", "Householder-type updates", "readout", "no: non-abelian"),
    ("Clifford nets, CGENN", "per layer", "none", "geometric product", "equivariant, static"),
    ("GATr, L-GATr", "per layer", "none", "invariant inner product", "equivariant, static"),
    ("LorentzNet", "per layer", "none", "Minkowski, (1,3)", "equivariant, static"),
    ("gauge-equivariant CNNs", "per layer", "parallel transport, mesh", "feature fields", "fixed geometry"),
    ("the lift", "carrier over the causal past", "P(x, x′) in SL(2,C)", "closure: tr, det, κ", "no: curvature, holonomy"),
]


def cell(s: str, col: int, row: int, color: ManimColor = FG, size: float = 15) -> Text:
    t = Text(s, font=FONT, font_size=size, color=color)
    w = COLS[col] - 0.15
    if t.width > w:
        t.scale_to_fit_width(w)
    x = X0 + sum(COLS[:col]) + 0.08
    y = TOP - ROW_H * (row + 0.5)
    return t.move_to((x + t.width / 2, y, 0.0))


def row_box(row: int, color: ManimColor, width: float = 2.0) -> Rectangle:
    return Rectangle(width=sum(COLS) + 0.1, height=ROW_H, stroke_color=color, stroke_width=width).move_to(
        (X0 + sum(COLS) / 2, TOP - ROW_H * (row + 0.5), 0.0))


class Chapter2(NarratedScene):
    def construct(self) -> None:
        title = Text("2 · The map of architectures", font=FONT, font_size=26, color=DIM).to_corner(UP + LEFT)
        self.add(title)
        head = VGroup(*[cell(h, c, 0, BUTTER, 17) for c, h in enumerate(HEAD)])
        rule = Line((X0, TOP - ROW_H, 0), (X0 + sum(COLS), TOP - ROW_H, 0), color=DIM, stroke_width=1.5)
        rows = [VGroup(*[cell(s, c, r + 1, FG if c else BLUE) for c, s in enumerate(row)])
                for r, row in enumerate(ROWS)]

        with self.say("Put the architectures on one map, with four questions.") as b:
            self.play(FadeIn(head[0]), FadeIn(rule), run_time=b.t(0.5))
        with self.say("What is the memory? What carries the past to the present? What is the score? "
                      "And do the steps commute?") as b:
            for k in range(1, 5):
                self.play(FadeIn(head[k], shift=DOWN * 0.1), run_time=b.t(0.2))

        def show(r: int, frac: float, b: Beat) -> None:
            self.play(FadeIn(rows[r], shift=LEFT * 0.1), run_time=b.t(frac))

        with self.say("A transformer: the memory is the cache, the past is carried by a mask and a rotation, "
                      "the score is a scalar, and the rotations commute.") as b:
            show(0, 0.6, b)
        with self.say("JEPA predicts the representation of a hidden or future part from the visible part, "
                      "in embedding space rather than in tokens.") as b:
            show(1, 0.6, b)
        with self.say("Its question is what to predict, not how to remember. It sits on a different axis of the map.") as b:
            self.play(rows[1].animate.set_opacity(0.55), run_time=b.t(0.4))
        with self.say("State-space models such as S4 and Mamba keep a fixed-size state and update it at every step: "
                      "the new state is a transition matrix times the old one, plus a term from the new input.",
                      spoken="State-space models such as S four and Mamba keep a fixed-size state and update it at "
                             "every step: the new state, h, is the transition matrix, A, times the old state, plus "
                             "the matrix B times the new input, x, and the output is read out as C times h.") as b:
            show(2, 0.5, b)
        diag = SurroundingRectangle(rows[2][4], color=PEACH, buff=0.06)
        with self.say("In Mamba the transition matrices are diagonal, so they commute. The order in which they are "
                      "multiplied cannot be seen in the product.") as b:
            self.play(FadeIn(diag), run_time=b.t(0.4))
        refs = Text("Merrill, Petty & Sabharwal 2024;  Grazzi et al. 2024;  Peng et al. 2025 (RWKV-7)", font=FONT,
                    font_size=14, color=DIM).move_to((0, -3.35, 0))
        with self.say("That is a real limit: under standard complexity assumptions, these state-space models cannot "
                      "track the state of a non-solvable group such as S₅.",
                      spoken="That is a real limit: under standard complexity assumptions, these state-space models "
                             "cannot track the state of a non-solvable group such as S five.") as b:
            self.play(FadeIn(refs), run_time=b.t(0.3))
        with self.say("Linear recurrences whose transitions do not commute, such as DeltaNet and RWKV-7, can track "
                      "such states when their eigenvalues may be negative. Order becomes part of the state.",
                      spoken="Linear recurrences whose transitions do not commute, such as Delta Net and R W K V "
                             "seven, can track such states when their eigenvalues may be negative. Order becomes "
                             "part of the state.") as b:
            show(3, 0.4, b)
            self.play(FadeOut(diag), FadeIn(SurroundingRectangle(rows[3][4], color=SAGE, buff=0.06)), run_time=b.t(0.3))
        with self.say("Clifford networks replace the dot product with the geometric product, and keep the whole "
                      "multivector.") as b:
            show(4, 0.5, b)
        with self.say("The Geometric Algebra Transformer, and its Lorentz version, score with an invariant inner "
                      "product built into the algebra.") as b:
            show(5, 0.5, b)
        with self.say("LorentzNet and other Lorentz-group networks score with the Minkowski product: one plus sign "
                      "and three minus signs.",
                      spoken="Lorentz Net and other Lorentz-group networks score with the Minkowski product: one "
                             "plus sign and three minus signs.") as b:
            show(6, 0.5, b)
        with self.say("Gauge-equivariant networks carry features across a surface by parallel transport.",
                      spoken="Gauge equivariant networks carry features across a surface by parallel transport.") as b:
            show(7, 0.5, b)
        with self.say("Each of these keeps one part of the structure. None keeps all of it at once: a causal past, "
                      "a non-abelian transport, an indefinite form, and readouts forced by the algebra.",
                      spoken="Each of these keeps one part of the structure. None keeps all of it at once: a causal "
                      "past, a non-abelian transport, an indefinite form, and readouts forced by the algebra. The "
                      "last row is the lift: the past is carried by a transport, P from x prime to x, in S L two C; "
                      "the closure is read by the trace, the determinant, and the Killing form, kappa; and the steps "
                      "do not commute, because of curvature and holonomy.") as b:
            show(8, 0.3, b)
            self.play(FadeIn(row_box(9, BUTTER, 3)), rows[8].animate.set_color(BUTTER), run_time=b.t(0.3))
        self.wait(0.6)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)

