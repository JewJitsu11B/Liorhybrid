"""Chapter 3. What the dot product throws away: the five restrictions, one scene each.
Exact statements: checks/check_lift.py (F1-F6); Lean: closure_trace_ne_zero (CalChecks/Final.lean)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Arrow, Axes, Circle, Create, DecimalNumber, Ellipse, FadeIn, FadeOut,
                   LaggedStart, Line, ManimColor, MathTex, Mobject, Polygon, Square, Text, ValueTracker, VGroup,
                   Write, always_redraw)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from narrated import NarratedScene  # noqa: E402
from palette import BLUE, BUTTER, DIM, FG, LAVENDER, PEACH, PINK, SAGE, ZERO  # noqa: E402

FONT = "DejaVu Sans"


def label(s: str, size: float = 22, color: ManimColor = FG) -> Text:
    return Text(s, font=FONT, font_size=size, color=color)


SUMMARY = ["the scalar part of a product,", "read by one fixed observer,", "transported flatly along a line,",
           "and mixed with real weights."]


def summary_lines() -> VGroup:
    head = label("Dot-product attention is", 28, FG)
    parts = [label(s, 28, c) for s, c in zip(SUMMARY, (BLUE, PEACH, SAGE, LAVENDER))]
    return VGroup(head, *parts).arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to((0, 0.2, 0))


class Chapter3(NarratedScene):
    def clear_all(self, keep: list[Mobject] | None = None) -> None:
        keep = keep or []
        self.play(*[FadeOut(m) for m in self.mobjects if m not in keep], run_time=0.5)

    def construct(self) -> None:
        title = label("3 · What the dot product throws away", 26, DIM).to_corner(UP + LEFT)
        self.add(title)

        summ = summary_lines()
        with self.say("Dot-product attention is the scalar part of a product, read by one fixed observer, "
                      "transported flatly along a line, and mixed with real weights.") as b:
            self.play(LaggedStart(*[FadeIn(x, shift=RIGHT * 0.2) for x in summ], lag_ratio=0.35), run_time=b.t(0.8))
        items = VGroup(*[label(s, 24, c) for s, c in [("1  transpose versus adjoint", FG), ("2  the rest of the product", FG),
                                                     ("3  normalization", FG), ("4  signature", FG), ("5  phase", FG)]]
                       ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to((0, -0.2, 0))
        with self.say("Take the five restrictions one at a time.") as b:
            self.play(FadeOut(summ), run_time=b.t(0.3))
            self.play(LaggedStart(*[FadeIn(x) for x in items], lag_ratio=0.2), run_time=b.t(0.6))
        self.clear_all([title])

        # 1. transpose versus adjoint
        h1 = label("1 · transpose versus adjoint", 26, BUTTER).move_to((0, 2.7, 0))
        real = MathTex(r"\mathbb{R}:\; J^{\top} = J^{\dagger}", color=FG, font_size=44).move_to((-3.2, 1.4, 0))
        cplx = MathTex(r"\mathbb{C}:\; J^{\top} \neq J^{\dagger}", color=PINK, font_size=44).move_to((3.2, 1.4, 0))
        with self.say("One: the transpose. Jᵀ flips a matrix across its diagonal. J†, the adjoint, flips it and "
                      "also takes the complex conjugate of every entry. Over the real numbers there is nothing to "
                      "conjugate, so the two are equal. Over the complex numbers they part.",
                      spoken="One: the transpose. J transpose flips a matrix across its diagonal. J dagger, the "
                      "adjoint, flips it, and also takes the complex conjugate of every entry. Over the real "
                      "numbers there is nothing to conjugate, so the two are equal. Over the complex numbers they "
                      "part.") as b:
            self.play(FadeIn(h1), run_time=b.t(0.2))
            self.play(Write(real), run_time=b.t(0.3))
            self.play(Write(cplx), run_time=b.t(0.3))
        J = MathTex(r"J=\begin{pmatrix}1 & i\\ 0 & 0\end{pmatrix}", color=FG, font_size=40).move_to((-4.2, -0.6, 0))
        t1 = MathTex(r"J J^{\top} = \begin{pmatrix}0&0\\0&0\end{pmatrix}", color=PINK, font_size=40).move_to((0.0, -0.1, 0))
        t2 = MathTex(r"J J^{\dagger} = \begin{pmatrix}2&0\\0&0\end{pmatrix}", color=SAGE, font_size=40).move_to((0.0, -1.7, 0))
        n1 = label("trace 0, with J not zero", 20, PINK).next_to(t1, RIGHT, buff=0.4)
        n2 = label("trace 0 only at J = 0", 20, SAGE).next_to(t2, RIGHT, buff=0.4)
        lean = label("Lean: closure_trace_ne_zero   SymPy: F1", 15, DIM).move_to((0, -2.9, 0))
        with self.say("Take J with first row 1 and i, and second row zero. Times its plain transpose, the corner "
                      "entry is 1 plus i squared, which is zero, and so is the whole product, though J is not. Times "
                      "its adjoint, the corner entry is 1 plus i times minus i: two. With the adjoint the trace is the "
                      "sum of the squared sizes of all the entries, so it is zero only when J is zero.",
                      spoken="Take J with first row one and i, and second row zero. Times its plain transpose, the "
                      "corner entry is one, plus i squared, which is zero, and so is the whole product, though J is "
                      "not. Times its adjoint, the corner entry is one, plus i times minus i: two. With the adjoint, "
                      "the trace is the sum of the squared sizes of all the entries, so it is zero only when J is "
                      "zero.") as b:
            self.play(FadeIn(J), run_time=b.t(0.15))
            self.play(Write(t1), FadeIn(n1), run_time=b.t(0.3))
            self.play(Write(t2), FadeIn(n2), FadeIn(lean), run_time=b.t(0.3))
        self.play(FadeOut(VGroup(J, t1, t2, n1, n2, real, cplx)), run_time=0.4)
        split = VGroup(
            MathTex(r"J^{\top}", color=FG, font_size=50).move_to((0, 1.2, 0)),
            MathTex(r"J^{\dagger}:\;\; J J^{\dagger}\ \text{(closure)} \;\to\; \operatorname{tr}\ \text{(Born)}",
                    color=SAGE, font_size=38).move_to((0, -0.1, 0)),
            MathTex(r"\operatorname{adj}:\;\; J\,\operatorname{adj}J = \det J\cdot 1 \;\to\; \text{(Lorentz)}",
                    color=BLUE, font_size=38).move_to((0, -1.2, 0)))
        arrows = VGroup(Arrow(split[0].get_bottom(), split[1].get_top(), color=DIM, buff=0.1),
                        Arrow(split[0].get_bottom(), split[2].get_top() + LEFT * 2.2, color=DIM, buff=0.1))
        with self.say("So the transpose splits in two. The adjoint gives the closure, J J†, and its trace is the "
                      "Born weight. The adjugate gives the form: J times its adjugate is the determinant of J times "
                      "the identity, and the determinant is the Lorentz interval.",
                      spoken="So the transpose splits in two. The adjoint gives the closure, J times J dagger, and "
                      "its trace is the Born weight. The adjugate gives the form: J times its adjugate is the "
                      "determinant of J, times the identity, and the determinant is the Lorentz interval.") as b:
            self.play(FadeIn(split[0]), run_time=b.t(0.15))
            self.play(Create(arrows[0]), FadeIn(split[1]), run_time=b.t(0.3))
            self.play(Create(arrows[1]), FadeIn(split[2]), run_time=b.t(0.3))
        self.clear_all([title])

        # 2. the rest of the product
        h2 = label("2 · the rest of the product", 26, BUTTER).move_to((0, 2.7, 0))
        grid = VGroup(*[Square(0.7, stroke_color=DIM, stroke_width=1.5, fill_color=ZERO, fill_opacity=1)
                        for _ in range(4)]).arrange_in_grid(2, 2, buff=0.06).move_to((-3.0, 0.6, 0))
        jk = MathTex(r"Q K^{\top}\;\to\; J J' = J J^{\dagger}\in \mathrm{Herm}(2) = \mathbb{R}^4", color=FG,
                     font_size=38).next_to(grid, UP, buff=0.3)
        sc = MathTex(r"\operatorname{Re}\operatorname{tr} J J^{\dagger}", color=BUTTER, font_size=34).next_to(grid, DOWN, buff=0.3)
        with self.say("Two: the rest of the product. Query and key are one type, as J and J′ are, and J′ is J†. The "
                      "lift sends Q to J and Kᵀ to J′ = J†, so Q Kᵀ goes to the closure J J′ = J J†: a Hermitian "
                      "matrix with four real "
                      "components. The score keeps one of them, the real part of the trace.",
                      spoken="Two: the rest of the product. Query and key are one type, as J and J prime are, and J "
                      "prime is J dagger. The lift sends the query, Q, to J, and the transposed key, K transpose, to "
                      "J prime, which is J dagger. So Q times K transpose goes to the "
                      "closure, J times J dagger: a Hermitian matrix with four real components. The score keeps one "
                      "of them, the real part of the trace.") as b:
            self.play(FadeIn(h2), FadeIn(grid), FadeIn(jk), run_time=b.t(0.35))
            self.play(grid[0].animate.set_fill(BUTTER, 1), FadeIn(sc), run_time=b.t(0.3))
            self.play(*[g.animate.set_opacity(0.3) for g in grid[1:]], run_time=b.t(0.2))
        o = np.array([2.0, -0.6, 0.0])
        va, vb = np.array([2.0, 0.3, 0.0]), np.array([0.7, 1.6, 0.0])
        wedge = Polygon(o, o + va, o + va + vb, o + vb, stroke_width=0, fill_color=LAVENDER, fill_opacity=0.35)
        aa = Arrow(o, o + va, buff=0, color=BLUE, stroke_width=5)
        bb = Arrow(o, o + vb, buff=0, color=PEACH, stroke_width=5)
        gp = MathTex(r"ab = a\cdot b + a\wedge b", color=FG, font_size=42).move_to((3.2, 2.0, 0))
        wl = label("the wedge: the plane of the pair, and its turning", 18, LAVENDER).move_to((3.0, -1.6, 0))
        with self.say("For two vectors a and b, the geometric product a b is the dot product, a number, plus the "
                      "wedge, a ∧ b: the plane the pair spans, with its sense of turning. Attention keeps the dot "
                      "and drops the wedge.",
                      spoken="For two vectors, ay and b, the geometric product, ay b, is the dot product, ay dot b, a "
                      "number, plus the wedge, ay wedge b: the plane the pair spans, with its sense of turning. Attention "
                      "keeps the dot, and drops the wedge.") as b:
            self.play(Create(aa), Create(bb), Write(gp), run_time=b.t(0.3))
            self.play(FadeIn(wedge), FadeIn(wl), run_time=b.t(0.3))
            self.play(wedge.animate.set_opacity(0.08), run_time=b.t(0.2))
        self.clear_all([title, h2])

        ang = ValueTracker(0.0)
        base = np.array([0.0, -0.6, 0.0])
        q_tip = base + np.array([0, 2.4, 0])
        ring = Ellipse(width=3.0, height=0.8, color=DIM, stroke_width=1.5).move_to(base + np.array([0, 1.4, 0]))
        qa = Arrow(base, q_tip, buff=0, color=BLUE, stroke_width=6)
        ql = MathTex("q", color=BLUE, font_size=40).next_to(q_tip, UP, buff=0.1)
        ka = always_redraw(lambda: Arrow(base, base + np.array([1.5 * np.cos(ang.get_value()), 1.4 + 0.4 * np.sin(ang.get_value()), 0]),
                                         buff=0, color=PEACH, stroke_width=5))
        score = VGroup(label("score q·k =", 22, FG), DecimalNumber(2.4 * 1.4, num_decimal_places=2, font_size=34, color=BUTTER)
                       ).arrange(RIGHT, buff=0.15).move_to((3.8, 0.6, 0))
        f4 = label("SymPy: F3, F4", 15, DIM).move_to((0, -2.9, 0))
        with self.say("Every key rotated about the query scores the same.") as b:
            self.play(Create(qa), FadeIn(ql), Create(ring), FadeIn(ka), FadeIn(score), FadeIn(f4), run_time=b.t(0.25))
            self.play(ang.animate.set_value(2 * np.pi), run_time=b.t(0.7))
        self.clear_all([title])

        # 3. normalization
        h3 = label("3 · normalization", 26, BUTTER).move_to((0, 2.7, 0))
        lam = ValueTracker(1.0)
        o3 = np.array([-4.5, -1.6, 0.0])
        a3, b3 = np.array([1.2, 0.5, 0.0]), np.array([1.4, 1.9, 0.0])
        av = always_redraw(lambda: Arrow(o3, o3 + lam.get_value() * a3, buff=0, color=BLUE, stroke_width=5))
        bv = Arrow(o3, o3 + b3, buff=0, color=PEACH, stroke_width=5)
        dot0 = float(a3 @ b3)
        cos0 = dot0 / float(np.linalg.norm(a3) * np.linalg.norm(b3))
        dotr = always_redraw(lambda: VGroup(label("scaled dot product", 22, FG), DecimalNumber(
            lam.get_value() * dot0 / np.sqrt(2), num_decimal_places=2, font_size=34, color=SAGE)).arrange(RIGHT, buff=0.2).move_to((2.6, 0.6, 0)))
        cosr = VGroup(label("cosine", 22, FG), DecimalNumber(cos0, num_decimal_places=2, font_size=34, color=PINK)
                      ).arrange(RIGHT, buff=0.2).move_to((2.6, -0.4, 0))
        note3 = label("cosine divides out the scale: the Born weight is gone", 18, PINK).move_to((2.0, -1.5, 0))
        with self.say("Three: normalization. Cosine attention divides out the scale, and forgets the Born weight. "
                      "Plain scaling by one over the square root of the dimension keeps it.") as b:
            self.play(FadeIn(h3), FadeIn(av), FadeIn(bv), FadeIn(dotr), FadeIn(cosr), run_time=b.t(0.2))
            self.play(lam.animate.set_value(2.4), run_time=b.t(0.3))
            self.play(lam.animate.set_value(0.6), run_time=b.t(0.25))
            self.play(FadeIn(note3), run_time=b.t(0.1))
        self.clear_all([title])

        # 4. signature
        h4 = label("4 · signature", 26, BUTTER).move_to((0, 2.7, 0))
        circ = Circle(radius=1.6, color=BLUE, stroke_width=4).move_to((-3.6, -0.3, 0))
        cl = label("positive definite: no null directions", 20, BLUE).next_to(circ, DOWN, buff=0.3)
        ax = VGroup(Line((1.4, -2.0, 0), (5.4, 2.0, 0), color=BUTTER, stroke_width=4),
                    Line((1.4, 2.0, 0), (5.4, -2.0, 0), color=BUTTER, stroke_width=4))
        al = label("indefinite: the null cone is in the form", 20, BUTTER).move_to((3.4, -2.4, 0))
        mask = VGroup(*[Square(0.26, stroke_color=DIM, stroke_width=1, fill_color=ZERO if j > i else DIM,
                                fill_opacity=1).move_to((-4.25 + 0.26 * j, 0.35 - 0.26 * i, 0))
                        for i in range(6) for j in range(6)])
        ml = label("so a mask is added from outside", 18, DIM).next_to(mask, UP, buff=0.25)
        with self.say("Four: the signature. A positive-definite score has no null cone, so causality has to be "
                      "imposed from outside, by a mask.") as b:
            self.play(FadeIn(h4), Create(circ), FadeIn(cl), run_time=b.t(0.3))
            self.play(Create(ax), FadeIn(al), run_time=b.t(0.3))
            self.play(FadeIn(mask), FadeIn(ml), run_time=b.t(0.25))
        self.clear_all([title])

        # 5. phase
        h5 = label("5 · phase", 26, BUTTER).move_to((0, 2.7, 0))
        axp = Axes(x_range=[0, 4 * np.pi, np.pi], y_range=[0, 4.4, 1], x_length=8.0, y_length=3.6,
                   axis_config={"color": DIM, "stroke_width": 1.5, "include_ticks": False}).move_to((0, -0.4, 0))
        amp = axp.plot(lambda d: 2 + 2 * np.cos(d), x_range=[0, 4 * np.pi], color=LAVENDER)
        prob = axp.plot(lambda d: 2.0, x_range=[0, 4 * np.pi], color=PEACH)
        la = label("amplitudes add: interference", 20, LAVENDER).move_to((3.6, 1.9, 0))
        lp = label("probabilities add: no Δ at all", 20, PEACH).move_to((-3.0, 1.9, 0))
        xl = MathTex(r"\Delta", color=DIM, font_size=34).next_to(axp.x_axis, RIGHT, buff=0.1)
        f6 = label("SymPy: F6", 15, DIM).move_to((0, -2.9, 0))
        with self.say("Five: phase. Softmax weights add as probabilities, never as amplitudes, so the interference "
                      "term between two paths cannot occur.",
                      spoken="Five: phase. Soft max weights add as probabilities, never as amplitudes, so the "
                      "interference term between two paths, which depends on their phase difference, delta, cannot "
                      "occur.") as b:
            self.play(FadeIn(h5), Create(axp), FadeIn(xl), run_time=b.t(0.2))
            self.play(Create(prob), FadeIn(lp), run_time=b.t(0.25))
            self.play(Create(amp), FadeIn(la), FadeIn(f6), run_time=b.t(0.35))
        self.wait(0.5)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)

