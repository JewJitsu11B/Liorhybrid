"""Chapter 6. Transport, curvature and holonomy: the memory. Numbers come from lorentz_model.py;
the exact statements are checked in checks/check_holonomy.py (H1-H7). Curvature as holonomy in
general (Ambrose-Singer) is cited, not machine-checked."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Arrow, Axes, Circle, Create, CubicBezier, Cross, Dot, Ellipse,
                   FadeIn, FadeOut, LaggedStart, Line, ManimColor, MathTex, MoveAlongPath, NumberLine, Polygon,
                   Rectangle, Square, Text, ValueTracker, VGroup, VMobject, Write, always_redraw)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lorentz_model import bloch, fringe, loop_holonomy, su2  # noqa: E402
from narrated import NarratedScene  # noqa: E402

from palette import BLUE, BUTTER, DIM, FG, LAVENDER, PEACH, PINK  # noqa: E402

C1, C2, CONE, FLUX = BLUE, PEACH, BUTTER, LAVENDER
FONT = "DejaVu Sans"
EX, EY, EZ = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])


def label(s: str, size: float = 22, color: ManimColor = FG) -> Text:
    return Text(s, font=FONT, font_size=size, color=color)


def view(v: np.ndarray) -> np.ndarray:
    """Orthographic view of the Bloch sphere: tilt 20 degrees, turn 35 degrees."""
    a, e = np.radians(35), np.radians(20)
    x = np.cos(a) * v[0] - np.sin(a) * v[1]
    y0 = np.sin(a) * v[0] + np.cos(a) * v[1]
    return np.array([x, np.cos(e) * v[2] - np.sin(e) * y0, np.sin(e) * v[2] + np.cos(e) * y0])


class Sphere2D(VGroup):
    def __init__(self, center: np.ndarray, radius: float) -> None:
        super().__init__()
        self.c, self.r = center, radius
        self.add(Circle(radius=radius, color=DIM, stroke_width=1.5).move_to(center))
        eq = [self.p(np.array([np.cos(u), np.sin(u), 0.0])) for u in np.linspace(0, 2 * np.pi, 120)]
        self.add(VMobject(stroke_color=DIM, stroke_width=1).set_points_as_corners(eq))

    def p(self, v: np.ndarray) -> np.ndarray:
        w = view(v)
        return self.c + self.r * np.array([w[0], w[1], 0.0])

    def path(self, vs: list[np.ndarray], color: ManimColor) -> VMobject:
        return VMobject(stroke_color=color, stroke_width=4).set_points_smoothly([self.p(v) for v in vs])


def rotate_path(v: np.ndarray, axis: np.ndarray, angle: float, n: int = 40) -> list[np.ndarray]:
    return [bloch(su2(axis, angle * k / n), v) for k in range(n + 1)]


def dial(center: np.ndarray, v: np.ndarray, color: ManimColor, r: float = 0.45) -> VGroup:
    """A carrier shown as its Bloch vector projected on the x-z plane."""
    return VGroup(Circle(radius=r, color=DIM, stroke_width=1.2).move_to(center),
                  Arrow(center, center + r * np.array([v[0], v[2], 0.0]), buff=0, color=color,
                        stroke_width=4, max_tip_length_to_length_ratio=0.3))


class Chapter6(NarratedScene):
    def construct(self) -> None:
        title = label("6 · Transport, curvature and holonomy: the memory", 26, DIM).to_corner(UP + LEFT)
        self.add(title)

        # --- RoPE as transport on a line
        line = NumberLine(x_range=[0, 6, 1], length=9, color=DIM, include_numbers=True,
                          font_size=26).move_to((0, 0.2, 0))
        ang = ValueTracker(0.0)
        vec = always_redraw(lambda: Arrow(line.n2p(ang.get_value()),
                                          line.n2p(ang.get_value()) + 0.9 * np.array(
                                              [np.cos(0.6 * ang.get_value() + 0.4), np.sin(0.6 * ang.get_value() + 0.4), 0]),
                                          buff=0, color=C1, stroke_width=5))
        with self.say("Back to rotary encoding. Moving along the positions rotates the vector step by step: "
                      "transport along a line, and the steps commute.") as b:
            self.play(Create(line), FadeIn(vec), run_time=b.t(0.25))
            self.play(ang.animate.set_value(5.0), run_time=b.t(0.6))
        with self.say("A line has no loops that cannot be shrunk, and the connection has no curvature, "
                      "so every loop brings the vector back unchanged.") as b:
            self.play(ang.animate.set_value(2.0), run_time=b.t(0.35))
            self.play(ang.animate.set_value(5.0), run_time=b.t(0.3))
            same = label("back unchanged", 22, CONE).next_to(line, DOWN, buff=0.9)
            self.play(FadeIn(same), run_time=b.t(0.15))
        ident = MathTex(r"\langle R_i\,q,\;R_j\,k\rangle = \langle q,\;R_{j-i}\,k\rangle", color=FG,
                        font_size=44).move_to((0, 2.3, 0))
        with self.say("That is why only the offset survives: rotating the query by Rᵢ and the key by Rⱼ scores the "
                      "same as rotating only the key, by Rⱼ₋ᵢ. The route between two positions leaves no trace.",
                      spoken="That is why only the offset survives: rotating the query by R i, and the key by R j, "
                      "scores the same as rotating only the key, by R of j minus i. The route between two positions "
                      "leaves no trace.") as b:
            self.play(Write(ident), run_time=b.t(0.5))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- the causal past and transport along causal paths
        top = np.array([0.0, 2.2, 0.0])
        past = Polygon(top, top + np.array([-3.6, -4.4, 0]), top + np.array([3.6, -4.4, 0]),
                       stroke_color=CONE, stroke_width=2, fill_color=CONE, fill_opacity=0.06)
        xdot = Dot(top, color=FG, radius=0.09)
        xl = MathTex("x", color=FG, font_size=40).next_to(xdot, UP, buff=0.1)
        rng = np.random.default_rng(5)
        evs = VGroup()
        for _ in range(14):
            h = rng.uniform(0.6, 4.2)
            w = rng.uniform(-0.75, 0.75) * h * 3.6 / 4.4
            evs.add(Dot(top + np.array([w, -h, 0]), color=DIM, radius=0.05))
        jl = MathTex(r"J^{-}(x)", color=CONE, font_size=40).move_to((3.1, 0.2, 0))
        with self.say("In the lift, the past is not a line. It is the causal past of an event x, written J⁻(x): "
                      "every event that can send a signal to x.",
                      spoken="In the lift, the past is not a line. It is the causal past of an event, x, written J "
                      "minus of x: every event that can send a signal to x.") as b:
            self.play(FadeIn(past), FadeIn(xdot), FadeIn(xl), run_time=b.t(0.3))
            self.play(LaggedStart(*[FadeIn(e) for e in evs], lag_ratio=0.05), FadeIn(jl), run_time=b.t(0.45))
        src = top + np.array([-0.9, -3.4, 0])
        sdot = Dot(src, color=C1, radius=0.1)
        sl = MathTex(r"x'", color=C1, font_size=40).next_to(sdot, DOWN, buff=0.1)
        p1 = CubicBezier(src, src + np.array([-1.0, 1.2, 0]), top + np.array([-0.6, -1.2, 0]), top)
        p1.set_stroke(C1, 4)
        pl = MathTex(r"P(x, x')", color=C1, font_size=36).move_to(top + np.array([-2.0, -1.6, 0]))
        with self.say("A carrier at a past event x′ is brought to the present event x by a transport, P(x, x′), "
                      "along a causal path.",
                      spoken="A carrier at a past event, x prime, is brought to the present event, x, by a "
                      "transport, P of x and x prime, along a causal path.") as b:
            self.play(FadeIn(sdot), FadeIn(sl), run_time=b.t(0.2))
            self.play(Create(p1), FadeIn(pl), run_time=b.t(0.5))
        p2 = CubicBezier(src, src + np.array([1.6, 0.9, 0]), top + np.array([0.9, -1.0, 0]), top)
        p2.set_stroke(C2, 4)
        v0 = np.array([1.0, 0.0, 0.0])
        a1 = bloch(su2(EX, 0.9) @ su2(EZ, 1.2), v0)
        a2 = bloch(su2(EZ, 1.2) @ su2(EX, 0.9), v0)
        d1 = dial(np.array([-4.6, 1.2, 0]), a1, C1)
        d2 = dial(np.array([4.6, 1.2, 0]), a2, C2)
        d1.add(label("route 1 arrives", 18, C1).next_to(d1, DOWN, buff=0.15))
        d2.add(label("route 2 arrives", 18, C2).next_to(d2, DOWN, buff=0.15))
        with self.say("Two routes from the same past event can disagree.") as b:
            self.play(Create(p2), run_time=b.t(0.45))
            self.play(FadeIn(d1), FadeIn(d2), run_time=b.t(0.35))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- curvature: a small loop
        side = 0.9
        sq = Square(side_length=2.4, color=FG, stroke_width=3).move_to((-3.2, 0.0, 0))
        area = label("enclosed area", 20, DIM).next_to(sq, DOWN, buff=0.25)
        h = bloch(loop_holonomy(side), v0)
        turn = float(np.degrees(np.arccos(np.clip(np.dot(h, v0), -1, 1))))
        da = dial(np.array([1.2, 0.0, 0.0]), v0, DIM, r=1.0)
        db = dial(np.array([1.2, 0.0, 0.0]), h, C1, r=1.0)
        curv = MathTex(r"1 + \tfrac{1}{2}\, i\, F_{\mu\nu}\, \delta\sigma^{\mu\nu}", color=FG,
                       font_size=46).move_to((3.8, 1.6, 0))
        tl = label(f"turn: {turn:.0f}°", 22, C1).move_to((3.8, -0.4, 0))
        cite = label("small loops: curvature (Ambrose–Singer; cited, not machine-checked)", 16, DIM).move_to((0, -2.9, 0))
        with self.say("Around a small loop, the disagreement is curvature. The carrier comes back multiplied by one "
                      "plus i times the field strength F times the area enclosed. The sum on screen counts the area "
                      "in both orientations, which is why it carries a half.",
                      spoken="Around a small loop, the disagreement is curvature. The carrier comes back multiplied "
                      "by one, plus one half, times the imaginary unit i, times the field strength, F mu nu, times "
                      "the small area, delta sigma mu nu, summed over mu and nu. The sum counts the area in both "
                      "orientations, which is why it carries a half.") as b:
            self.play(Create(sq), FadeIn(area), FadeIn(da), run_time=b.t(0.35))
            self.play(FadeIn(db), Write(curv), FadeIn(tl), run_time=b.t(0.4))
            self.play(FadeIn(cite), run_time=b.t(0.15))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- Aharonov-Bohm and the two-path fringe
        tube = Circle(radius=0.55, color=FLUX, fill_color=FLUX, fill_opacity=0.35).move_to((-3.2, 0.3, 0))
        phl = MathTex(r"\Phi", color=FG, font_size=40).move_to(tube)
        s0 = np.array([-5.6, 0.3, 0])
        s1 = np.array([-0.8, 0.3, 0])
        up = CubicBezier(s0, s0 + np.array([1.0, 2.0, 0]), s1 + np.array([-1.0, 2.0, 0]), s1).set_stroke(C1, 4)
        dn = CubicBezier(s0, s0 + np.array([1.0, -2.0, 0]), s1 + np.array([-1.0, -2.0, 0]), s1).set_stroke(C2, 4)
        f0 = label("no field on either path", 20, DIM).move_to((-3.2, -2.2, 0))
        with self.say("Around a loop that cannot be shrunk, a difference can survive with no field on the path at "
                      "all. That is the Aharonov–Bohm effect.",
                      spoken="Around a loop that cannot be shrunk, a difference can survive with no field on the "
                             "path at all. That is the Aharonov Bohm effect.") as b:
            self.play(FadeIn(tube), FadeIn(phl), run_time=b.t(0.2))
            self.play(Create(up), Create(dn), run_time=b.t(0.45))
            self.play(FadeIn(f0), run_time=b.t(0.2))
        ax = Axes(x_range=[0, 4 * np.pi, np.pi], y_range=[0, 4.4, 1], x_length=5.2, y_length=3.0,
                  axis_config={"color": DIM, "stroke_width": 1.5, "include_ticks": False}).move_to((3.4, 0.2, 0))
        curve = ax.plot(lambda u: fringe(float(u)), x_range=[0, 4 * np.pi], color=FLUX)
        phi = ValueTracker(0.0)
        dot = always_redraw(lambda: Dot(ax.c2p(phi.get_value(), fringe(phi.get_value())), color=FG, radius=0.08))
        flab = MathTex(r"4\cos^2(\Phi/2)", color=FLUX, font_size=38).next_to(ax, UP, buff=0.15)
        flab.add(MathTex("4", color=DIM, font_size=28).next_to(ax.c2p(0, 4), LEFT, buff=0.15),
                 MathTex("0", color=DIM, font_size=28).next_to(ax.c2p(0, 0), LEFT, buff=0.15))
        xlab = MathTex(r"\Phi", color=DIM, font_size=34).next_to(ax.x_axis, RIGHT, buff=0.1)
        with self.say("Two paths around a flux tube Φ interfere. The brightness at the screen is four times the "
                      "cosine squared of half the flux: it swings between four and zero as the flux grows, though no "
                      "field touches either path.",
                      spoken="Two paths around a flux tube interfere. The brightness at the screen is four times "
                      "the cosine squared of half the flux: it swings between four and zero as the flux grows, "
                      "though no field touches either path.") as b:
            self.play(Create(ax), FadeIn(xlab), Create(curve), FadeIn(flab), FadeIn(dot), run_time=b.t(0.35))
            self.play(phi.animate.set_value(4 * np.pi), run_time=b.t(0.55))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- non-abelian: order matters
        order = MathTex(r"P(\gamma_2)\,P(\gamma_1) \;\neq\; P(\gamma_1)\,P(\gamma_2)", color=FG,
                        font_size=46).move_to((0, 2.4, 0))
        with self.say("Write P(γ) for the transport along a path γ. When transports do not commute, P(γ₂) P(γ₁), "
                      "path one first, differs from P(γ₁) P(γ₂), path two first. Order matters.",
                      spoken="Write P of gamma for the transport along a path, gamma. When transports do not "
                      "commute, path one and then path two differs from path two and then path one. Order "
                      "matters.") as b:
            self.play(Write(order), run_time=b.t(0.6))
        sph = Sphere2D(np.array([-2.6, -0.6, 0.0]), 2.0)
        start = np.array([0.6, -0.6, 0.53]) / np.linalg.norm([0.6, -0.6, 0.53])
        pa1 = rotate_path(start, EX, 1.4)
        pa2 = rotate_path(pa1[-1], EZ, 1.4)
        pb1 = rotate_path(start, EZ, 1.4)
        pb2 = rotate_path(pb1[-1], EX, 1.4)
        ga = VGroup(sph.path(pa1, C1), sph.path(pa2, C1))
        gb = VGroup(sph.path(pb1, C2), sph.path(pb2, C2))
        s_dot = Dot(sph.p(start), color=FG, radius=0.11)
        ea = Dot(sph.p(pa2[-1]), color=C1, radius=0.12)
        eb = Dot(sph.p(pb2[-1]), color=C2, radius=0.12)
        key = VGroup(label("event 1, then event 2", 22, C1), label("event 2, then event 1", 22, C2)
                     ).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to((3.4, -0.2, 0))
        with self.say("The same past events, carried in two causal orders, arrive as different carriers.") as b:
            self.play(Create(sph), FadeIn(s_dot), run_time=b.t(0.2))
            self.play(Create(ga), FadeIn(key[0]), run_time=b.t(0.3))
            self.play(Create(gb), FadeIn(key[1]), run_time=b.t(0.3))
            self.bring_to_front(s_dot)
            self.play(FadeIn(ea), FadeIn(eb), run_time=b.t(0.1))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        diag = MathTex(r"\mathrm{diag}(a)\,\mathrm{diag}(b) = \mathrm{diag}(b)\,\mathrm{diag}(a)", color=FG,
                       font_size=42).move_to((0, 1.2, 0))
        mamba = label("Mamba: diagonal transitions commute", 24, DIM).next_to(diag, DOWN, buff=0.35)
        refs = label("state tracking: Merrill et al. 2024; Grazzi et al. 2024", 16, DIM).move_to((0, -2.9, 0))
        with self.say("In a state space model like Mamba, the transition matrices are diagonal, and diagonal "
                      "matrices multiply entry by entry, so diag(a) diag(b) equals diag(b) diag(a): the product "
                      "does not depend on the order.",
                      spoken="In a state space model like Mamba, the transition matrices are diagonal, and diagonal "
                      "matrices multiply entry by entry, so the diagonal of ay, times the diagonal of b, equals the "
                      "diagonal of b, times the diagonal of ay: the product does not depend on the order.") as b:
            self.play(Write(diag), run_time=b.t(0.45))
            self.play(FadeIn(mamba), FadeIn(refs), run_time=b.t(0.3))
        rec = label("order recorded in the transport, not in an index", 26, CONE).move_to((0, -1.2, 0))
        with self.say("So this memory records the order of events in the transport itself, not in an index.") as b:
            self.play(FadeIn(rec), run_time=b.t(0.5))
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.5)

        # --- stateful: the transported closure
        cache = VGroup(*[Square(0.42, stroke_color=DIM, stroke_width=1, fill_color=ManimColor("#2a2a3a"),
                                fill_opacity=1) for _ in range(9)]).arrange(RIGHT, buff=0.06).move_to((-3.2, 1.0, 0))
        cl = label("cache of tokens", 22, DIM).next_to(cache, UP, buff=0.25)
        xc = Cross(cache, stroke_color=PINK, stroke_width=4)
        clos = MathTex(r"J J^{\dagger} \;\mapsto\; P\, J J^{\dagger}\, P^{\dagger}", color=FG,
                       font_size=46).move_to((3.0, 1.0, 0))
        acc = label("accumulated over the causal past", 22, CONE).next_to(clos, DOWN, buff=0.3)
        state = VGroup(*[Square(0.6, stroke_color=CONE, stroke_width=2, fill_color=ManimColor("#3a3320"),
                                fill_opacity=1) for _ in range(4)]).arrange_in_grid(2, 2, buff=0.05).move_to((3.0, -1.6, 0))
        sl2 = label("one Hermitian state", 20, CONE).next_to(state, DOWN, buff=0.2)
        with self.say("And it is stateful. The closure, J J†, re-enters the law as the current. Carried along a "
                      "path, it becomes P J J† P†, so the state is the accumulated, transported closure, not a cache "
                      "of tokens.",
                      spoken="And it is stateful. The closure, J times J dagger, re-enters the law as the current. "
                      "Carried along a path, it becomes P times J times J dagger times P dagger, so the state is the "
                      "accumulated, transported closure, not a cache of tokens.") as b:
            self.play(FadeIn(cache), FadeIn(cl), run_time=b.t(0.15))
            self.play(Write(clos), run_time=b.t(0.3))
            self.play(FadeIn(acc), FadeIn(state), FadeIn(sl2), run_time=b.t(0.25))
            self.play(Create(xc), run_time=b.t(0.15))
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)
