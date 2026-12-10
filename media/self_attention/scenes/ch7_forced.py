"""Chapter 7. The forced nonlinearity, and the summary.
Exact statements: checks/check_lift.py (F7, F8, F9); Lean (CalChecks): closure_smul, chsh_local,
chsh_tsirelson, chsh_quantum_attained."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Create, FadeIn, FadeOut, LaggedStart, Line, ManimColor, MathTex,
                   NumberLine, Rectangle, Text, Triangle, VGroup, Write)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from narrated import NarratedScene  # noqa: E402
from palette import BLUE, BUTTER, DIM, FG, LAVENDER, PEACH, PINK, SAGE  # noqa: E402

FONT = "DejaVu Sans"


def label(s: str, size: float = 22, color: ManimColor = FG) -> Text:
    return Text(s, font=FONT, font_size=size, color=color)


class Chapter7(NarratedScene):
    def construct(self) -> None:
        title = label("7 · The forced nonlinearity", 26, DIM).to_corner(UP + LEFT)
        self.add(title)

        sm = MathTex(r"w_{ij} = \frac{e^{s_{ij}}}{\sum_{j'} e^{s_{ij'}}}", color=FG, font_size=50).move_to((0, 1.4, 0))
        alts = label("softmax  ·  sigmoid  ·  ReLU  ·  linear: all in use", 22, DIM).move_to((0, -0.4, 0))
        chosen = label("a choice", 26, PEACH).move_to((0, -1.4, 0))
        with self.say("In attention, the nonlinearity is softmax: each weight wᵢⱼ is the exponential of its score, "
                      "divided by the sum of the exponentials across the row. It works, but it is a choice: sigmoid, "
                      "ReLU and linear attention are all in use.",
                      spoken="In attention, the nonlinearity is soft max: each weight, w i j, is e to the power of "
                      "its score, s i j, divided by the sum, over j prime across the row, of e to the s i j prime. "
                      "It works, but it is a choice: "
                      "sigmoid, rel you, and linear attention are all in use.") as b:
            self.play(Write(sm), run_time=b.t(0.4))
            self.play(FadeIn(alts), FadeIn(chosen), run_time=b.t(0.4))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        lin = MathTex(r"\mathrm{Hom}_K\big(M_2(\mathbb{C}),\,\mathrm{Herm}(2)\big) = 0", color=PINK,
                      font_size=42).move_to((0, 1.7, 0))
        quad = MathTex(r"\mathrm{Hom}_K\big(\mathrm{Sym}^2 M_2(\mathbb{C}),\,\mathrm{Herm}(2)\big) = \mathbb{R}\cdot c",
                       color=SAGE, font_size=42).move_to((0, 0.6, 0))
        cdef = MathTex(r"c(J) = J J^{\dagger}", color=BUTTER, font_size=50).move_to((0, -0.6, 0))
        act = MathTex(r"K = SL(2,\mathbb{C})\times U(2):\quad J\mapsto G J U^{\dagger},\quad X\mapsto G X G^{\dagger}",
                      color=DIM, font_size=30).move_to((0, -1.8, 0))
        tags = label("SymPy: F7, F8 (solved outright)   Lean: closure_smul", 15, DIM).move_to((0, -2.9, 0))
        with self.say("Here it is forced. Let K, SL(2,ℂ) times U(2), act on the carrier J by G J U†, and on a "
                      "Hermitian matrix X by G X G†. The linear maps from carriers to Hermitian matrices that respect "
                      "this action: there are none, only zero. The quadratic ones form a single line: every one is a "
                      "multiple of c(J) = J J†, the carrier times its own conjugate transpose. That is the closure.",
                      spoken="Here it is forced. Let the group K, S L two C times U two, act on the carrier, J, by "
                      "G times J times U dagger, and on a Hermitian matrix, X, by G times X times G dagger. The linear "
                      "maps from carriers "
                      "to Hermitian matrices that respect this action: there are none, only zero. The quadratic ones "
                      "form a single line: every one is a multiple of c of J, equals J times J dagger, the carrier "
                      "times its own conjugate transpose. That is the closure.") as b:
            self.play(FadeIn(act), run_time=b.t(0.15))
            self.play(Write(lin), run_time=b.t(0.25))
            self.play(Write(quad), run_time=b.t(0.25))
            self.play(Write(cdef), FadeIn(tags), run_time=b.t(0.2))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        top = MathTex(r"J J^{\dagger}", color=BUTTER, font_size=52).move_to((0, 1.9, 0))
        boxes = VGroup(
            VGroup(MathTex(r"\operatorname{tr}", color=SAGE, font_size=46), label("Born", 24, SAGE)).arrange(DOWN, buff=0.25),
            VGroup(MathTex(r"\det", color=BLUE, font_size=46), label("Lorentz", 24, BLUE)).arrange(DOWN, buff=0.25),
            VGroup(MathTex(r"\kappa = \operatorname{tr}(\mathrm{ad}\,\mathrm{ad})", color=LAVENDER, font_size=40),
                   label("Killing", 24, LAVENDER)).arrange(DOWN, buff=0.25)).arrange(RIGHT, buff=1.6).move_to((0, -0.6, 0))
        lines = VGroup(*[Line(top.get_bottom(), bx.get_top(), color=DIM, buff=0.15) for bx in boxes])
        with self.say("From the closure come three readouts: Born from its trace, Lorentz from its determinant, and "
                      "Killing from κ, the trace of ad times ad: the Lie bracket applied twice.",
                      spoken="From the closure come three readouts: Born from its trace, Lorentz from its "
                      "determinant, and Killing from kappa, the trace of ad times ad: the Lie bracket applied "
                      "twice.") as b:
            self.play(FadeIn(top), run_time=b.t(0.15))
            self.play(LaggedStart(*[FadeIn(VGroup(ln, bx)) for ln, bx in zip(lines, boxes)], lag_ratio=0.4),
                      run_time=b.t(0.7))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        nl = NumberLine(x_range=[0, 3, 0.5], length=9, color=DIM, include_numbers=True, font_size=26,
                        decimal_number_config={"num_decimal_places": 1}).move_to((0, -0.6, 0))

        def marker(x: float, color: ManimColor, text: str, up: bool) -> VGroup:
            p = nl.n2p(x)
            tri = Triangle(color=color, fill_color=color, fill_opacity=1).scale(0.12)
            tri.rotate(np.pi if up else 0).move_to(p + (UP if up else DOWN) * 0.3)
            t = label(text, 20, color).next_to(tri, UP if up else DOWN, buff=0.15)
            return VGroup(tri, t)
        loc = marker(2.0, PEACH, "local, real convex scores: |S| ≤ 2", True)
        tsi = marker(2 * np.sqrt(2), LAVENDER, "joint closure of two carriers: 2√2, attained", False)
        bar = Rectangle(width=nl.n2p(2 * np.sqrt(2))[0] - nl.n2p(2.0)[0], height=0.18, stroke_width=0,
                        fill_color=LAVENDER, fill_opacity=0.5)
        bar.move_to((nl.n2p(2.0) + nl.n2p(2 * np.sqrt(2))) / 2)
        ch = label("CHSH", 26, FG).move_to((0, 2.2, 0))
        tags = label("Lean: chsh_local, chsh_tsirelson, chsh_quantum_attained   SymPy: F9", 15, DIM).move_to((0, -2.9, 0))
        with self.say("Real convex scores obey the classical bound of two in the CHSH test. The joint closure of "
                      "two carriers reaches two times the square root of two.",
                      spoken="Real convex scores obey the classical bound of two in the C H S H test. The joint closure "
                             "of two carriers reaches two times the square root of two.") as b:
            self.play(FadeIn(ch), Create(nl), run_time=b.t(0.2))
            self.play(FadeIn(loc), run_time=b.t(0.25))
            self.play(FadeIn(bar), FadeIn(tsi), FadeIn(tags), run_time=b.t(0.3))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        head = label("Dot-product attention is", 28, FG)
        parts = [label(s, 28, c) for s, c in [("the scalar part of a product,", BLUE),
                                               ("read by one fixed observer,", PEACH),
                                               ("transported flatly along a line,", SAGE),
                                               ("and mixed with real weights.", LAVENDER)]]
        summ = VGroup(head, *parts).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to((-2.2, 0.4, 0))
        with self.say("So, once more: dot-product attention is the scalar part of a product, read by one fixed "
                      "observer, transported flatly along a line, and mixed with real weights.") as b:
            self.play(LaggedStart(*[FadeIn(x) for x in summ], lag_ratio=0.3), run_time=b.t(0.8))
        lifts = [("the whole closure", BLUE), ("readouts in every frame", PEACH),
                 ("curved, non-abelian transport", SAGE), ("amplitudes that interfere", LAVENDER)]
        news = VGroup()
        strikes = VGroup()
        for p, (s, c) in zip(parts, lifts):
            strikes.add(Line(p.get_left(), p.get_right(), color=PINK, stroke_width=4))
            news.add(label("→ " + s, 24, c).next_to(p, RIGHT, buff=0.5))
        final = label("a causal past · a curved non-abelian transport · a light cone in the form · forced readouts",
                      20, BUTTER).move_to((0, -2.5, 0))
        with self.say("Lift each restriction, and what is left is a field: a causal past, a curved non-abelian "
                      "transport, an indefinite form with a light cone, and readouts the algebra forces.") as b:
            for st, nw in zip(strikes, news):
                self.play(Create(st), FadeIn(nw, shift=RIGHT * 0.2), run_time=b.t(0.17))
            self.play(FadeIn(final), run_time=b.t(0.2))
        self.wait(1.0)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)

