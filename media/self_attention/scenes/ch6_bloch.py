"""Chapter 6. The Bloch ball, and how it transforms. Numbers come from lorentz_model.py; the exact
statements are checked in checks/check_bloch.py (B1-B7) and in the Clifford edition's Lean rows
(su2_acts_by_rotation, boost_changes_trace, purity_unit_trace, purity_velocity, purity_boost_dependent)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Axes, Circle, Create, DashedLine, Dot, FadeIn, FadeOut,
                   LaggedStart, Line, ManimColor, MathTex, Polygon, Rectangle, Text, Transform, ValueTracker,
                   VGroup, VMobject, Write, always_redraw)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lorentz_model import I2, SX, SY, SZ, congruence, coords, su2  # noqa: E402
from narrated import NarratedScene  # noqa: E402

from palette import BLUE, BUTTER, DIM, FG, LAVENDER, PEACH, PINK, SAGE  # noqa: E402

CONE = BUTTER
FONT = "DejaVu Sans"
EZ = np.array([0, 0, 1.0])


def label(s: str, size: float = 22, color: ManimColor = FG) -> Text:
    return Text(s, font=FONT, font_size=size, color=color)


def boost_z(rapidity: float) -> np.ndarray:
    """G = exp(rapidity sz / 2) in SL(2,C); X -> G X G^dagger boosts along z."""
    return np.cosh(rapidity / 2) * I2 + np.sinh(rapidity / 2) * SZ


def act(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bloch vector of G (1 + v.sigma) G^dagger, renormalized to unit trace."""
    c = coords(congruence(g, I2 + v[0] * SX + v[1] * SY + v[2] * SZ))
    return np.asarray(c[1:] / c[0])


def view(v: np.ndarray) -> np.ndarray:
    """Orthographic view: tilt 20 degrees, turn 35 degrees (the same view as the holonomy chapter)."""
    a, e = np.radians(35), np.radians(20)
    x = np.cos(a) * v[0] - np.sin(a) * v[1]
    y0 = np.sin(a) * v[0] + np.cos(a) * v[1]
    return np.array([x, np.cos(e) * v[2] - np.sin(e) * y0, np.sin(e) * v[2] + np.cos(e) * y0])


def purity_color(r: float) -> ManimColor:
    """Pink at the surface (pure), blue at the center (maximally mixed)."""
    return ManimColor.from_rgb(np.array(BLUE.to_rgb()) * (1 - r) + np.array(PINK.to_rgb()) * r)


class Chapter6(NarratedScene):
    def construct(self) -> None:
        title = label("6 · The Bloch ball, and how it transforms", 26, DIM).to_corner(UP + LEFT)
        self.add(title)

        # --- from the cone to the ball
        ax = Axes(x_range=[-2.4, 2.4, 1], y_range=[0, 2.4, 1], x_length=5.6, y_length=3.6,
                  axis_config={"color": DIM, "stroke_width": 2}, tips=False).move_to((-3.4, -0.6, 0))
        xl = MathTex(r"|\mathbf{x}|", color=DIM, font_size=32).next_to(ax.x_axis, RIGHT, buff=0.1)
        tl = MathTex("t", color=DIM, font_size=32).next_to(ax.y_axis, UP, buff=0.1)
        cone = VGroup(Line(ax.c2p(0, 0), ax.c2p(-2.3, 2.3), color=CONE, stroke_width=3),
                      Line(ax.c2p(0, 0), ax.c2p(2.3, 2.3), color=CONE, stroke_width=3))
        fill = Polygon(ax.c2p(0, 0), ax.c2p(-2.3, 2.3), ax.c2p(2.3, 2.3), stroke_width=0,
                       fill_color=CONE, fill_opacity=0.08)
        closure = MathTex(r"J J^{\dagger} = t + \mathbf{x}\cdot\boldsymbol{\sigma},\qquad "
                          r"t^{2} - |\mathbf{x}|^{2} = |\det J|^{2} \ge 0", color=FG, font_size=40).move_to((0, 2.5, 0))
        with self.say("Chapter five ended on the light cone. The closure, J J†, is t plus x dot sigma, and t² minus "
                      "|x|² is |det J|², which is never negative. So every closure sits inside the future cone.",
                      spoken="Chapter five ended on the light cone. The closure, J J dagger, is t plus x dot sigma, "
                      "and t squared, minus the length of x squared, equals the absolute value of the determinant of "
                      "J, squared, which is never negative. So every closure sits inside the future cone.") as b:
            self.play(Create(ax), FadeIn(xl), FadeIn(tl), run_time=b.t(0.2))
            self.play(Create(cone), FadeIn(fill), run_time=b.t(0.25))
            self.play(Write(closure), run_time=b.t(0.4))

        cut = DashedLine(ax.c2p(-2.3, 1), ax.c2p(2.3, 1), color=FG, stroke_width=2)
        seg = Line(ax.c2p(-1, 1), ax.c2p(1, 1), color=PINK, stroke_width=7)
        norm = MathTex(r"\hat\rho = \tfrac{1}{2}\left(1 + \mathbf{v}\cdot\boldsymbol{\sigma}\right),\qquad "
                       r"\mathbf{v} = \mathbf{x}/t,\qquad |\mathbf{v}| \le 1", color=FG, font_size=40).move_to((0, 2.5, 0))
        ball_c, ball_r = np.array([3.4, -0.5, 0]), 1.8
        ball = Circle(radius=ball_r, color=PINK, stroke_width=3, fill_color=BLUE, fill_opacity=0.10).move_to(ball_c)
        eq = VMobject(stroke_color=DIM, stroke_width=1.2).set_points_as_corners(
            [ball_c + ball_r * np.array([*view(np.array([np.cos(u), np.sin(u), 0.0]))[:2], 0])
             for u in np.linspace(0, 2 * np.pi, 120)])
        bl = label("the Bloch ball", 22, PINK).next_to(ball, DOWN, buff=0.25)
        with self.say("Divide out the overall scale. What is left is rho hat, one half of one plus v dot sigma, with "
                      "v equal to x over t. Slicing the cone at t equal to one gives every direction of v with length "
                      "at most one: a ball.",
                      spoken="Divide out the overall scale. What is left is rho hat, equal to one half of: one, plus v "
                      "dot sigma, with v equal to x over t. Slicing the cone at t equal to one gives every direction "
                      "of v with length at most one: a ball.") as b:
            self.play(Transform(closure, norm), run_time=b.t(0.3))
            self.play(Create(cut), Create(seg), run_time=b.t(0.25))
            self.play(FadeIn(ball), Create(eq), FadeIn(bl), run_time=b.t(0.3))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- what the radius means: purity
        bc, br = np.array([-3.0, -0.4, 0]), 2.2
        shells = VGroup(*[Circle(radius=br * r, stroke_width=0, fill_color=purity_color(r), fill_opacity=0.22)
                          .move_to(bc) for r in np.linspace(1.0, 0.1, 10)])
        rim = Circle(radius=br, color=PINK, stroke_width=4).move_to(bc)
        ctr = Dot(bc, color=BLUE, radius=0.09)
        pur = MathTex(r"\operatorname{tr}\hat\rho^{\,2} = \tfrac{1}{2}\left(1 + |\mathbf{v}|^{2}\right)", color=FG,
                      font_size=46).move_to((2.8, 1.9, 0))
        det = MathTex(r"\det\hat\rho = \tfrac{1}{4}\left(1 - |\mathbf{v}|^{2}\right)", color=DIM,
                      font_size=40).move_to((2.8, 0.9, 0))
        keys = VGroup(label("surface, |v| = 1: pure, rank one (null)", 22, PINK),
                      label("inside, |v| < 1: mixed (timelike)", 22, LAVENDER),
                      label("center, v = 0: maximally mixed", 22, BLUE)).arrange(DOWN, buff=0.3, aligned_edge=LEFT
                                                                                 ).move_to((2.8, -1.2, 0))
        with self.say("The radius is purity. The trace of rho hat squared is one half of one plus |v|², and the "
                      "determinant is one quarter of one minus |v|².",
                      spoken="The radius is purity. The trace of rho hat squared equals one half of: one, plus the "
                      "length of v squared. And the determinant equals one quarter of: one, minus the length of v "
                      "squared.") as b:
            self.play(LaggedStart(*[FadeIn(s) for s in shells], lag_ratio=0.08), Create(rim), run_time=b.t(0.4))
            self.play(Write(pur), run_time=b.t(0.3))
            self.play(Write(det), run_time=b.t(0.25))
        with self.say("On the surface the determinant is zero: the state is pure, rank one, a null direction. Inside, "
                      "it is mixed and timelike. The center is maximally mixed. The Bloch radius is the velocity of "
                      "the closure.") as b:
            self.play(FadeIn(keys[0]), rim.animate.set_stroke(width=8), run_time=b.t(0.3))
            self.play(FadeIn(keys[1]), rim.animate.set_stroke(width=4), run_time=b.t(0.25))
            self.play(FadeIn(keys[2]), FadeIn(ctr), run_time=b.t(0.25))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- the surface is the Riemann sphere; SL(2,C) acts by Mobius transforms
        sc, sr = np.array([-3.2, -0.5, 0]), 2.1
        sph = VGroup(Circle(radius=sr, color=DIM, stroke_width=1.5).move_to(sc),
                     VMobject(stroke_color=DIM, stroke_width=1).set_points_as_corners(
                         [sc + sr * np.array([*view(np.array([np.cos(u), np.sin(u), 0.0]))[:2], 0])
                          for u in np.linspace(0, 2 * np.pi, 120)]))
        grid = [np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
                for th in np.linspace(0.25, np.pi - 0.25, 7) for ph in np.linspace(0, 2 * np.pi, 14, endpoint=False)]
        rot = ValueTracker(0.0)
        rap = ValueTracker(0.0)

        def on_sphere(v: np.ndarray) -> Dot:
            def make() -> Dot:
                w = act(boost_z(rap.get_value()), act(su2(EZ, rot.get_value()), v))
                p = view(w)
                front = p[2] > -0.05
                return Dot(sc + sr * np.array([p[0], p[1], 0.0]), radius=0.055 if front else 0.035,
                           color=PINK if front else DIM)
            return always_redraw(make)
        pts = VGroup(*[on_sphere(v) for v in grid])
        pure = MathTex(r"J J^{\dagger} \propto \psi\,\psi^{\dagger},\qquad \psi = (1,\, z)", color=FG,
                       font_size=42).move_to((2.9, 1.9, 0))
        mob = MathTex(r"z \;\mapsto\; \frac{c + d\,z}{a + b\,z}", color=FG, font_size=48).move_to((2.9, 0.5, 0))
        gl = MathTex(r"G = \begin{pmatrix} a & b \\ c & d \end{pmatrix} \in SL(2,\mathbb{C})", color=DIM,
                     font_size=36).move_to((2.9, -0.9, 0))
        with self.say("Look at the surface. A pure closure is ψ ψ† for a single two-component ψ, which we can write as "
                      "one and z. So the surface is the Riemann sphere of the complex number z.",
                      spoken="Look at the surface. A pure closure is psi times psi dagger, for a single two component "
                      "psi, which we can write as one, and z. So the surface is the Riemann sphere of the complex "
                      "number z.") as b:
            self.play(Create(sph), run_time=b.t(0.25))
            self.play(LaggedStart(*[FadeIn(p) for p in pts], lag_ratio=0.01), Write(pure), run_time=b.t(0.55))
        with self.say("A matrix G, with entries a, b, c and d, in SL(2,ℂ), sends z to c plus d z, over a plus b z: "
                      "a Möbius transform. A rotation turns the sphere rigidly.",
                      spoken="A matrix G, with entries a, b, c and d, in S L two C, sends z to: c plus d z, over a "
                      "plus b z. That is a Mobius transform. A rotation turns the sphere rigidly.") as b:
            self.play(Write(mob), FadeIn(gl), run_time=b.t(0.45))
            self.play(rot.animate.set_value(1.6), run_time=b.t(0.45))
        with self.say("A boost does not. It crowds the points toward one pole, but every point stays on the sphere.") as b:
            self.play(rap.animate.set_value(1.3), run_time=b.t(0.7))
        with self.say("Pure stays pure under the whole Lorentz group.") as b:
            self.play(rap.animate.set_value(0.0), run_time=b.t(0.8))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- inside the ball: rotations versus boosts (the x-z slice is kept by a boost along z)
        dc, dr = np.array([-3.4, -0.5, 0]), 2.2
        disc = Circle(radius=dr, color=PINK, stroke_width=3, fill_color=BLUE, fill_opacity=0.06).move_to(dc)
        zax = Line(dc + DOWN * (dr + 0.25), dc + UP * (dr + 0.25), color=DIM, stroke_width=1.2)
        zl = MathTex("v_z", color=DIM, font_size=30).next_to(zax, UP, buff=0.05)
        lat = [np.array([x, 0.0, z]) for x in np.linspace(-0.8, 0.8, 7) for z in np.linspace(-0.8, 0.8, 7)
               if x * x + z * z <= 0.72]
        rap2 = ValueTracker(0.0)
        rot2 = ValueTracker(0.0)
        ey = np.array([0, 1.0, 0])

        def in_disc(v: np.ndarray, color: ManimColor = FG, r: float = 0.05) -> Dot:
            def make() -> Dot:
                w = act(boost_z(rap2.get_value()), act(su2(ey, rot2.get_value()), v))
                return Dot(dc + dr * np.array([w[0], w[2], 0.0]), radius=r,
                           color=purity_color(float(np.linalg.norm(w))) if color is FG else color)
            return always_redraw(make)
        cloud = VGroup(*[in_disc(v) for v in lat])
        center = in_disc(np.zeros(3), BUTTER, 0.1)
        with self.say("Now look inside, on a slice through the ball. A rotation turns every point rigidly and keeps "
                      "its purity.") as b:
            self.play(FadeIn(disc), Create(zax), FadeIn(zl), FadeIn(cloud), FadeIn(center), run_time=b.t(0.35))
            self.play(rot2.animate.set_value(1.2), run_time=b.t(0.5))
        vadd = MathTex(r"v_{\parallel}' = \frac{v_{\parallel} + \beta}{1 + \beta\, v_{\parallel}},\qquad "
                       r"v_{\perp}' = \frac{v_{\perp}}{\gamma\,(1 + \beta\, v_{\parallel})}", color=FG,
                       font_size=40).move_to((2.9, 1.7, 0))
        bdef = MathTex(r"\beta = \tanh\eta,\qquad \gamma = \cosh\eta", color=DIM, font_size=34).move_to((2.9, 0.5, 0))
        with self.say("A boost with rapidity η is Einstein's velocity addition: v parallel prime is v parallel plus β, "
                      "over one plus β v parallel, and v perpendicular prime is v perpendicular over γ times one plus "
                      "β v parallel.",
                      spoken="A boost with rapidity eta is Einstein's velocity addition. v parallel prime equals: v "
                      "parallel plus beta, over one plus beta v parallel. And v perpendicular prime equals v "
                      "perpendicular, over gamma, times one plus beta v parallel. Here beta is the hyperbolic tangent "
                      "of eta, and gamma is the hyperbolic cosine of eta.") as b:
            self.play(Write(vadd), run_time=b.t(0.35))
            self.play(FadeIn(bdef), run_time=b.t(0.15))
            self.play(rap2.animate.set_value(1.0), run_time=b.t(0.4))
        mv = label("the center moves to v = β", 22, BUTTER).move_to((2.9, -0.6, 0))
        inv = label("only pure vs. mixed is Lorentz-invariant", 22, PINK).move_to((2.9, -1.4, 0))
        kl = label("inside: the Klein model of hyperbolic space; boosts are its isometries", 18, DIM).move_to((0, -3.05, 0))
        with self.say("The center moves to v equal to β. The maximally mixed state no longer looks maximally mixed, so "
                      "purity depends on the frame. The surface stays the surface: only pure versus mixed is "
                      "Lorentz-invariant.",
                      spoken="The center moves to v equal to beta. The maximally mixed state no longer looks maximally "
                      "mixed, so purity depends on the frame. The surface stays the surface: only pure versus mixed "
                      "is Lorentz invariant.") as b:
            self.play(FadeIn(mv), run_time=b.t(0.3))
            self.play(rap2.animate.set_value(-0.8), run_time=b.t(0.4))
            self.play(FadeIn(inv), run_time=b.t(0.2))
        with self.say("The inside of the ball is the Klein model of hyperbolic space, and boosts are its isometries.") as b:
            self.play(FadeIn(kl), rap2.animate.set_value(0.0), run_time=b.t(0.8))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- the right action is invisible
        right = MathTex(r"J \mapsto J\,U^{\dagger}:\qquad (J U^{\dagger})(J U^{\dagger})^{\dagger} = J J^{\dagger}",
                        color=FG, font_size=46).move_to((0, 1.6, 0))
        left = MathTex(r"J \mapsto G\,J:\qquad J J^{\dagger} \mapsto G\,J J^{\dagger}\,G^{\dagger}", color=FG,
                       font_size=46).move_to((0, 0.0, 0))
        note = label("only G moves the ball", 24, BUTTER).move_to((0, -1.5, 0))
        with self.say("The other action, J times U dagger, on the right, does nothing to the closure: U U† is one. "
                      "Only G, on the left, moves the ball.",
                      spoken="The other action, J times U dagger, on the right, does nothing to the closure, because U "
                      "times U dagger is one. Only G, on the left, moves the ball.") as b:
            self.play(Write(right), run_time=b.t(0.4))
            self.play(Write(left), run_time=b.t(0.3))
            self.play(FadeIn(note), run_time=b.t(0.15))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- back to attention: Born trades with Killing under a boost, Lorentz is kept
        reads = VGroup(MathTex(r"\langle X\rangle_0 = t", color=BLUE, font_size=38),
                       MathTex(r"N(X) = t^{2} - |\mathbf{x}|^{2}", color=SAGE, font_size=38),
                       MathTex(r"-\tfrac{1}{8}\,\kappa(IX, IX) = |\mathbf{x}|^{2}", color=PEACH, font_size=38)
                       ).arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to((-3.3, 0.6, 0))
        tags = VGroup(label("Born", 22, BLUE), label("Lorentz", 22, SAGE), label("Killing", 22, PEACH))
        for t_, r_ in zip(tags, reads):
            t_.next_to(r_, LEFT, buff=0.35)
        with self.say("Now the three readouts of the closure. Born reads the scalar part, t. Lorentz reads t² minus "
                      "|x|². Killing reads |x|².",
                      spoken="Now the three readouts of the closure. Born reads the scalar part, t. Lorentz reads t "
                      "squared, minus the length of x squared. Killing reads the length of x squared.") as b:
            self.play(LaggedStart(*[FadeIn(VGroup(t_, r_)) for t_, r_ in zip(tags, reads)], lag_ratio=0.35),
                      run_time=b.t(0.8))
        eta = ValueTracker(0.0)
        base = (1.0, 0.0, 0.0, 0.6)                    # t, x: a timelike closure with N = 1 - 0.36
        y0 = -2.2

        def bars() -> VGroup:
            c = coords(congruence(boost_z(eta.get_value()), base[0] * I2 + base[3] * SZ))
            t2, x2 = float(c[0] ** 2), float(c[3] ** 2)
            s = 0.55
            bt = Rectangle(width=0.8, height=max(1e-3, s * t2), stroke_width=0, fill_color=BLUE, fill_opacity=0.8)
            bx = Rectangle(width=0.8, height=max(1e-3, s * x2), stroke_width=0, fill_color=PEACH, fill_opacity=0.8)
            bn = Rectangle(width=0.8, height=s * (t2 - x2), stroke_width=0, fill_color=SAGE, fill_opacity=0.8)
            bt.move_to((1.8, y0 + bt.height / 2, 0))
            bx.move_to((3.0, y0 + bx.height / 2, 0))
            bn.move_to((4.2, y0 + bn.height / 2, 0))
            return VGroup(bt, bx, bn)
        bg = always_redraw(bars)
        bl2 = VGroup(MathTex("t^2", color=BLUE, font_size=32).move_to((1.8, y0 - 0.35, 0)),
                     MathTex(r"|\mathbf{x}|^2", color=PEACH, font_size=32).move_to((3.0, y0 - 0.35, 0)),
                     MathTex("N", color=SAGE, font_size=32).move_to((4.2, y0 - 0.35, 0)))
        with self.say("Boost the closure. t² and |x|² grow together, and their difference, N, does not move. A boost "
                      "trades Born for Killing and keeps Lorentz.",
                      spoken="Boost the closure. t squared and the length of x squared grow together, and their "
                      "difference, N, does not move. A boost trades Born for Killing, and keeps Lorentz.") as b:
            self.play(FadeIn(bg), FadeIn(bl2), run_time=b.t(0.2))
            self.play(eta.animate.set_value(1.0), run_time=b.t(0.6))
        dp = label("the dot product reads only the scalar part: the part a boost redefines", 22, BUTTER
                   ).move_to((0, 2.4, 0))
        with self.say("The dot product reads only the scalar part, and that is exactly the part a boost redefines. "
                      "How much of a score is scalar is a choice of time axis.") as b:
            self.play(FadeIn(dp), run_time=b.t(0.35))
            self.play(eta.animate.set_value(0.0), run_time=b.t(0.45))
        with self.say("Rotations are what transport does to the ball. Next: transport around a loop, and the "
                      "rotation it leaves behind.") as b:
            self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=b.t(0.5))
        self.wait(0.5)
        self.play(FadeOut(title), run_time=0.6)
