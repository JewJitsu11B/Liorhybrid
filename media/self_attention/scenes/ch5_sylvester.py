"""Chapter 5. Sylvester's law and the light cone. Numbers come from lorentz_model.py;
the exact statements are checked in checks/check_lorentz.py (L1-L7)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Axes, Create, Cross, DecimalNumber, Dot, FadeIn, FadeOut,
                   LaggedStart, Line, ReplacementTransform, ManimColor, MathTex, Polygon, Rectangle, SurroundingRectangle,
                   Text, ValueTracker, VGroup, Write, always_redraw)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lorentz_model import bilinear_signs, boost_x, congruence, coords, herm, inertia  # noqa: E402
from narrated import NarratedScene  # noqa: E402

from palette import BLUE, BUTTER, DIM, FG, PINK  # noqa: E402

POS, NEG, CONE = PINK, BLUE, BUTTER
FONT = "DejaVu Sans"


def label(s: str, size: float = 22, color: ManimColor = FG) -> Text:
    return Text(s, font=FONT, font_size=size, color=color)


def bars(ev: np.ndarray, width: float = 0.32, gap: float = 0.08, height: float = 1.3) -> VGroup:
    """Signed bars, scaled so the largest magnitude has the given height."""
    g = VGroup()
    peak = float(np.max(np.abs(ev))) or 1.0
    for n, v in enumerate(ev):
        h = max(abs(float(v)) / peak * height, 0.03)
        r = Rectangle(width=width, height=h, stroke_width=0, fill_opacity=1,
                      fill_color=POS if v > 0 else NEG)
        r.move_to((n * (width + gap), h / 2 if v > 0 else -h / 2, 0.0))
        g.add(r)
    return g


class Chapter5(NarratedScene):
    def construct(self) -> None:
        title = label("5 · Sylvester's law and the light cone", 26, DIM).to_corner(UP + LEFT)
        self.add(title)

        # --- Sylvester's law: congruence keeps the signs
        rng = np.random.default_rng(4)
        d0 = np.array([2.2, 1.2, -0.8, -1.6, -2.4])
        g = rng.normal(size=(5, 5))
        ev1 = np.sort(np.linalg.eigvalsh(g @ np.diag(d0) @ g.T))[::-1] / 4
        law = MathTex(r"X \;\mapsto\; G\,X\,G^{\dagger}", color=FG, font_size=56).move_to((0, 2.3, 0))
        b0 = bars(d0).move_to((-2.8, 0.0, 0))
        b1 = bars(ev1).move_to((2.8, 0.0, 0))
        l0 = label("before", 20, DIM).next_to(b0, DOWN, buff=0.5)
        l1 = label("after a change of basis on both sides", 20, DIM).next_to(b1, DOWN, buff=0.5)
        counts = label("2 positive, 3 negative, in both", 24, FG).move_to((0, -2.6, 0))
        with self.say("Sylvester's law of inertia: send a Hermitian matrix X to G X G†, for any invertible G. That "
                      "changes the basis on both sides at once, and the number of positive, negative and zero "
                      "directions never changes.",
                      spoken="Sylvester's law of inertia: send a Hermitian matrix, X, to G, X, G dagger, for any "
                      "invertible matrix G. That changes the basis on both sides at once, and the number of "
                      "positive, negative and zero directions never changes.") as b:
            self.play(Write(law), run_time=b.t(0.2))
            self.play(FadeIn(b0), FadeIn(l0), run_time=b.t(0.2))
            self.play(ReplacementTransform(b0.copy(), b1), FadeIn(l1), run_time=b.t(0.3))
            self.play(FadeIn(counts), run_time=b.t(0.15))

        cong = VGroup(MathTex(r"G\,X\,G^{\dagger}", color=FG, font_size=48),
                      label("congruence: keeps the signs", 22, CONE)).arrange(DOWN, buff=0.3).move_to((-3.2, 0.2, 0))
        sim = VGroup(MathTex(r"S\,X\,S^{-1}", color=DIM, font_size=48),
                     label("similarity: keeps the eigenvalues", 22, DIM)).arrange(DOWN, buff=0.3).move_to((3.2, 0.2, 0))
        with self.say("G X G† is a congruence. S X S⁻¹, with the inverse on the right, is a similarity. A "
                      "similarity keeps the eigenvalues themselves. A congruence keeps only their signs, and the "
                      "signs are what matter here.",
                      spoken="G, X, G dagger is a congruence. S, X, S inverse, with the inverse on the right, is a "
                      "similarity. A similarity keeps the eigenvalues themselves. A congruence keeps only their "
                      "signs, and the signs are what matter here.") as b:
            self.play(FadeOut(VGroup(b0, b1, l0, l1, counts, law)), run_time=b.t(0.15))
            self.play(FadeIn(cong), FadeIn(sim), run_time=b.t(0.3))
            self.play(Create(SurroundingRectangle(cong, color=CONE, buff=0.2)), run_time=b.t(0.2))
        self.play(FadeOut(VGroup(cong, sim)), *[FadeOut(m) for m in self.mobjects if m is not title],
                  run_time=0.4)

        # --- Hermitian 2x2 as spacetime
        mat = MathTex(r"X=\begin{pmatrix} t+z & x-iy\\ x+iy & t-z\end{pmatrix}", color=FG, font_size=40)
        det = MathTex(r"\det X = t^2-x^2-y^2-z^2", color=FG, font_size=40)
        sig = MathTex(r"(+,-,-,-)", color=CONE, font_size=40)
        info = VGroup(mat, det, sig).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to((3.6, 1.2, 0))
        ax = Axes(x_range=[-2.2, 2.2, 1], y_range=[-0.2, 2.6, 1], x_length=6.0, y_length=4.6,
                  axis_config={"color": DIM, "stroke_width": 1.5, "include_ticks": False}).move_to((-3.2, -0.5, 0))
        xl = label("x", 22, DIM).next_to(ax.x_axis, RIGHT, buff=0.1)
        tl = label("t", 22, DIM).next_to(ax.y_axis, UP, buff=0.1)
        with self.say("Every two by two Hermitian matrix is written with four real numbers: t + z and t − z on "
                      "the diagonal, x − iy and x + iy off it. That is a point in spacetime: half the trace is the "
                      "time t, and x, y and z are space. Its determinant is t² minus x², y² and z²: the Minkowski "
                      "interval, with one plus sign and three minus signs.",
                      spoken="Every two by two Hermitian matrix is written with four real numbers: t plus z, and t "
                      "minus z, on the diagonal, and x minus i y, and x plus i y, off it. That is a point in "
                      "spacetime: half the trace is the time, t, and x, y and z are space. Its determinant is t "
                      "squared, minus x squared, minus y squared, minus z squared: the Minkowski interval, with one "
                      "plus sign and three minus signs.") as b:
            self.play(Write(mat), run_time=b.t(0.25))
            self.play(Create(ax), FadeIn(xl), FadeIn(tl), run_time=b.t(0.2))
            self.play(Write(det), run_time=b.t(0.2))
            self.play(FadeIn(sig), run_time=b.t(0.1))

        cone = VGroup(Line(ax.c2p(0, 0), ax.c2p(-2.2, 2.2), color=CONE, stroke_width=3),
                      Line(ax.c2p(0, 0), ax.c2p(2.2, 2.2), color=CONE, stroke_width=3))
        fill = Polygon(ax.c2p(0, 0), ax.c2p(-2.2, 2.2), ax.c2p(2.2, 2.2), stroke_width=0,
                       fill_color=CONE, fill_opacity=0.08)
        null = VGroup(MathTex(r"\det X = 0", color=CONE, font_size=40),
                      label("pure states: the light cone", 22, CONE)).arrange(DOWN, buff=0.2).move_to((3.6, -1.6, 0))
        with self.say("The matrices with determinant zero form a cone. They are the pure states, the boundary of "
                      "hyperbolic space, and the cone is the light cone.") as b:
            self.play(Create(cone), FadeIn(fill), run_time=b.t(0.4))
            self.play(FadeIn(null), run_time=b.t(0.25))

        # --- a boost slides points along hyperbolas
        rap = ValueTracker(0.0)
        seeds = [(1.0, 0.0), (1.0, 0.45), (1.0, -0.45), (0.6, 0.0), (0.6, 0.3)]
        bases = []
        for t0, x0 in seeds:
            bases.append(herm(t0, x0, 0.0, 0.0))
        def pos(m: np.ndarray) -> np.ndarray:
            c = coords(congruence(boost_x(rap.get_value()), m))
            return ax.c2p(float(c[1]), float(c[0]))
        def mover(m: np.ndarray) -> Dot:
            return always_redraw(lambda: Dot(pos(m), radius=0.07, color=FG))
        dots = VGroup(*[mover(m) for m in bases])
        hyp = VGroup()
        for t0, x0 in seeds:
            s2 = t0**2 - x0**2
            rs = np.linspace(-1.6, 1.6, 80)
            pts = [ax.c2p(float(np.sqrt(s2) * np.sinh(u)), float(np.sqrt(s2) * np.cosh(u))) for u in rs]
            pts = [p for p in pts if abs(p[0] - ax.c2p(0, 0)[0]) < 3.0 and p[1] < ax.c2p(0, 2.6)[1]]
            hyp.add(VGroup(*[Line(pts[i], pts[i + 1], color=DIM, stroke_width=1.2) for i in range(len(pts) - 1)]))
        track = bases[1]
        born = always_redraw(lambda: VGroup(
            label("Born reading, tr X =", 22, FG),
            DecimalNumber(float(np.trace(congruence(boost_x(rap.get_value()), track)).real), num_decimal_places=3,
                          font_size=34, color=FG)).arrange(RIGHT, buff=0.15).move_to((3.6, -1.1, 0)))
        detv = VGroup(label("det X =", 22, FG),
                      DecimalNumber(float(np.linalg.det(track).real), num_decimal_places=3, font_size=34,
                                    color=CONE)).arrange(RIGHT, buff=0.15).move_to((3.6, -1.8, 0))
        ring = always_redraw(lambda: Dot(pos(track), radius=0.13, color=CONE, fill_opacity=0).set_stroke(CONE, 3))
        with self.say("A boost slides each point along its hyperbola. The trace, which is the Born reading, "
                      "changes. The determinant, and with it the signature, does not.") as b:
            self.play(FadeOut(null), FadeOut(sig), FadeIn(hyp), FadeIn(dots), FadeIn(ring), run_time=b.t(0.15))
            self.play(FadeIn(born), FadeIn(detv), run_time=b.t(0.1))
            self.play(rap.animate.set_value(0.9), run_time=b.t(0.3))
            self.play(rap.animate.set_value(-0.7), run_time=b.t(0.35))
        with self.say("So the causal structure is the same in every frame, and it can be read from the form itself.") as b:
            self.play(rap.animate.set_value(0.0), run_time=b.t(0.5))
            self.play(cone.animate.set_stroke(width=6), run_time=b.t(0.25))
            self.play(cone.animate.set_stroke(width=3), run_time=b.t(0.2))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- Killing form (3,3) and the identity
        rot = VGroup(*[MathTex(s, color=NEG, font_size=44) for s in (r"i\sigma_x", r"i\sigma_y", r"i\sigma_z")]
                     ).arrange(RIGHT, buff=0.6)
        bst = VGroup(*[MathTex(s, color=POS, font_size=44) for s in (r"\sigma_x", r"\sigma_y", r"\sigma_z")]
                     ).arrange(RIGHT, buff=0.6)
        rl = label("rotations: −16 each", 22, NEG)
        bl = label("boosts: +16 each", 22, POS)
        kill = VGroup(VGroup(rot, rl).arrange(DOWN, buff=0.3), VGroup(bst, bl).arrange(DOWN, buff=0.3)
                      ).arrange(RIGHT, buff=1.6).move_to((0, 1.4, 0))
        lean = label("Lean (CalChecks): killingForm_real_rotation, killingForm_real_boost, "
                     "killingForm_real_orthogonal", 16, DIM).move_to((0, 0.1, 0))
        with self.say("The real Killing form has three negative directions and three positive ones. The rotations, "
                      "i times each Pauli matrix, give minus sixteen. The boosts, the Pauli matrices themselves, "
                      "give plus sixteen.") as b:
            self.play(FadeIn(rot), FadeIn(rl), run_time=b.t(0.35))
            self.play(FadeIn(bst), FadeIn(bl), run_time=b.t(0.35))
            self.play(FadeIn(lean), run_time=b.t(0.15))

        ident = MathTex(r"\det X", r"=", r"\tfrac14(\operatorname{tr}X)^2", r"+", r"\tfrac18\,\kappa(iX,iX)",
                        color=FG, font_size=50).move_to((0, -1.5, 0))
        tags = VGroup(label("Lorentz", 20, CONE).next_to(ident[0], DOWN, buff=0.35),
                      label("Born, squared", 20, CONE).next_to(ident[2], DOWN, buff=0.35),
                      label("Killing: minus distance squared", 20, CONE).next_to(ident[4], DOWN, buff=0.85))
        with self.say("One identity ties the three together. The determinant of X equals a quarter of the square "
                      "of its trace, plus one eighth of the Killing form of iX with itself. The first term is t², "
                      "from the Born reading. The Killing term is minus the squared length of the space part.",
                      spoken="One identity ties the three together. The determinant of X equals a quarter of the "
                      "square of its trace, plus one eighth of the Killing form of i X with itself. The first term "
                      "is t squared, from the Born reading. The Killing term is minus the squared length of the "
                      "space part.") as b:
            self.play(Write(ident), run_time=b.t(0.45))
            self.play(LaggedStart(*[FadeIn(x) for x in tags], lag_ratio=0.3), run_time=b.t(0.4))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- attention's form, honestly
        form = MathTex(r"q\,k'^{\top} \;=\; x\, W_Q W_K^{\top}\, x'^{\top}", color=FG, font_size=48).move_to((0, 2.4, 0))
        with self.say("Now look at attention honestly. The score of a query against a key is x W_Q, times the "
                      "transpose of x′ W_K. That is x, times W_Q W_Kᵀ, times x′ transposed. So the form attention "
                      "applies to its inputs is the query matrix times the transpose of the key matrix.",
                      spoken="Now look at attention honestly. The score of a query against a key is x times the "
                      "query matrix, times the transpose of x prime times the key matrix. That is x, times the query "
                      "matrix times the transpose of the key matrix, times x prime transposed. So the form "
                      "attention applies to its inputs is the query matrix times the transpose of the key "
                      "matrix.") as b:
            self.play(Write(form), run_time=b.t(0.6))
        lift = MathTex(r"q\to J,\qquad k'^{\top}\to J' = J^{\dagger},\qquad q\,k'^{\top}\to J J' = J J^{\dagger}",
                       color=BUTTER, font_size=38).move_to((0, 1.55, 0))
        with self.say("In the lift, the query goes to J and the transposed key to J′, which is J†, so the score "
                      "goes to J J†. The form that the closure carries is the one this chapter is about.",
                      spoken="In the lift, the query goes to J, and the transposed key to J prime, which is J dagger, so the "
                      "score goes to J times J prime, which is J times J dagger. The form that the closure carries is "
                      "the one this chapter is about.") as b:
            self.play(Write(lift), run_time=b.t(0.5))

        rows = VGroup()
        for s in range(4):
            ev = bilinear_signs(s)
            p, n, _ = inertia(ev)
            row = VGroup(label(f"seed {s}", 20, DIM), bars(ev, 0.28, 0.06, 0.38),
                         label(f"{p} positive, {n} negative", 20, FG)).arrange(RIGHT, buff=0.5)
            rows.add(row)
        rows.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to((0, -0.3, 0))
        with self.say("Call it B. Its symmetric part, half of B plus Bᵀ, is half of the two matrices side by side, times a "
                      "block matrix that swaps the halves, times their transpose. The swap has as many negative "
                      "directions as positive ones, so by Sylvester's law the symmetric part of B does too: here "
                      "four and four, and in a typical head sixty four and sixty four. It is not positive definite, "
                      "in any basis.",
                      spoken="Call it B: the query matrix times the transpose of the key matrix. Its symmetric part, half of B"
                      " plus B transpose, is one half times the two matrices side by side, times a block matrix with "
                      "zero on the diagonal and the identity off it, which swaps the halves, times their transpose. The"
                      " swap has as many negative directions as positive ones, so by Sylvester's law, the symmetric "
                      "part of B does too: here four and four, and in a typical head sixty four and sixty four. It is "
                      "not positive definite, in any basis.") as b:
            self.play(LaggedStart(*[FadeIn(r) for r in rows], lag_ratio=0.25), run_time=b.t(0.55))
            note = MathTex(r"B = W_Q W_K^{\top}:\;\; \tfrac12\big(B+B^{\top}\big) = \tfrac12[W_Q\;W_K]\begin{pmatrix}0&I\\I&0\end{pmatrix}[W_Q\;W_K]^{\top}"
                           r"\;\Rightarrow\;(h,h)", color=CONE, font_size=34).move_to((0, -2.75, 0))
            self.play(FadeIn(note), run_time=b.t(0.25))
        with self.say("But which directions are positive is learned. It changes from one training run to the next, "
                      "and nothing ties it to the order of events.") as b:
            self.play(*[r[1].animate.set_opacity(0.45) for r in rows], run_time=b.t(0.4))
            self.play(*[r[1].animate.set_opacity(1.0) for r in rows], run_time=b.t(0.4))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- the carrier's form
        ax2 = Axes(x_range=[-2.2, 2.2, 1], y_range=[-2.2, 2.2, 1], x_length=4.6, y_length=4.6,
                   axis_config={"color": DIM, "stroke_width": 1.5, "include_ticks": False}).move_to((-3.0, -0.4, 0))
        cone2 = VGroup(Line(ax2.c2p(-2.1, -2.1), ax2.c2p(2.1, 2.1), color=CONE, stroke_width=3),
                       Line(ax2.c2p(-2.1, 2.1), ax2.c2p(2.1, -2.1), color=CONE, stroke_width=3))
        mask = VGroup(*[Rectangle(width=0.3, height=0.3, stroke_color=DIM, stroke_width=1,
                                  fill_color=ManimColor("#15151f") if j > i else ManimColor("#2a2a3a"),
                                  fill_opacity=1).move_to((2.2 + 0.3 * j, 0.6 - 0.3 * i, 0))
                        for i in range(6) for j in range(6)])
        x_mask = Cross(mask, stroke_color=NEG, stroke_width=4)
        fixed = label("signature fixed by the algebra, kept by SL(2,C)", 22, CONE).move_to((2.9, -1.7, 0))
        with self.say("Here, the signature is fixed by the algebra and kept by the whole Lorentz group. "
                      "The light cone is not a mask. It is part of the form.") as b:
            self.play(Create(ax2), Create(cone2), run_time=b.t(0.3))
            self.play(FadeIn(mask), run_time=b.t(0.15))
            self.play(Create(x_mask), FadeIn(fixed), run_time=b.t(0.3))
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)
