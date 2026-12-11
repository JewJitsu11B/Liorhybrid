"""Chapter 4. Grades: what a multivector carries. Identities are checked in checks/check_grades.py.

The carrier M2(C) = Cl(3,0) splits by grade 1 + 3 + 3 + 1: scalar, vectors sigma_j, bivectors
sigma_j sigma_k, pseudoscalar sigma_1 sigma_2 sigma_3 = i. The quaternion units e_j = -i sigma_j are
bivectors. J = sum Z_a e_a splits by grade through Re and Im of Z_a; dagger is reversion, so J J^dagger
keeps grades 0 and 1 only; a dot product keeps grade 0 of a product of vectors.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Arc, Arrow, Dot, FadeIn, FadeOut, LaggedStart, Line, ManimColor, MathTex,
                   Mobject, Polygon, SurroundingRectangle, Text, VGroup, Write)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from narrated import NarratedScene  # noqa: E402
from palette import BLUE, BUTTER, DIM, FG, LAVENDER, PEACH, PINK, SAGE  # noqa: E402

FONT = "DejaVu Sans"
GRADE_COLORS = [SAGE, BLUE, PEACH, LAVENDER]


def label(s: str, size: float = 22, color: ManimColor = FG) -> Text:
    return Text(s, font=FONT, font_size=size, color=color)


def icon(grade: int) -> VGroup:
    """A small picture of each grade: a point, an arrow, an oriented plane, an oriented volume."""
    c = GRADE_COLORS[grade]
    if grade == 0:
        return VGroup(Dot((0, 0, 0), radius=0.12, color=c))
    if grade == 1:
        return VGroup(Arrow((-0.5, -0.35, 0), (0.5, 0.35, 0), buff=0, color=c, stroke_width=5))
    if grade == 2:
        p = Polygon((-0.55, -0.35, 0), (0.35, -0.35, 0), (0.55, 0.35, 0), (-0.35, 0.35, 0),
                    color=c, fill_color=c, fill_opacity=0.35, stroke_width=2)
        turn = Arc(radius=0.22, start_angle=0.3, angle=4.6, color=FG, stroke_width=3).add_tip(tip_length=0.12)
        return VGroup(p, turn)
    front = Polygon((-0.5, -0.45, 0), (0.25, -0.45, 0), (0.25, 0.3, 0), (-0.5, 0.3, 0),
                    color=c, fill_color=c, fill_opacity=0.25, stroke_width=2)
    off = np.array([0.25, 0.2, 0])
    back = front.copy().shift(off).set_fill(opacity=0.1)
    edges = VGroup(*[Line(v, v + off, color=c, stroke_width=2) for v in front.get_vertices()])
    return VGroup(back, edges, front)


class Chapter4(NarratedScene):
    def clear_all(self, keep: list[Mobject] | None = None) -> None:
        keep = keep or []
        self.play(*[FadeOut(m) for m in self.mobjects if m not in keep], run_time=0.5)

    def construct(self) -> None:
        title = label("4 · Grades: what a multivector carries", 26, DIM).to_corner(UP + LEFT)
        with self.say("An embedding is a list of numbers of one kind. The carrier holds four kinds, and the kind of "
                      "a number is called its grade.") as b:
            self.play(FadeIn(title), run_time=b.t(0.3))

        # --- the four grades
        names = ["scalar", "vectors", "bivectors", "pseudoscalar"]
        elems = [r"1", r"\sigma_1,\ \sigma_2,\ \sigma_3", r"\sigma_2\sigma_3,\ \sigma_3\sigma_1,\ \sigma_1\sigma_2",
                 r"\sigma_1\sigma_2\sigma_3"]
        means = ["a size", "a direction", "an oriented plane:\na rotation", "an oriented volume:\nhere, the phase i"]
        xs = [-5.0, -1.9, 1.6, 5.0]
        cols = []
        for g in range(4):
            c = GRADE_COLORS[g]
            col = VGroup(label(f"grade {g}", 22, c), label(names[g], 20, FG),
                         MathTex(elems[g], color=c, font_size=34), icon(g),
                         label(means[g], 17, DIM)).arrange(DOWN, buff=0.32)
            if col[4].width > 3.1:
                col[4].scale_to_fit_width(3.1)
            cols.append(col.move_to((xs[g], 0.0, 0)).to_edge(UP, buff=1.3))
        count = MathTex(r"1+3+3+1 = 8 = \dim_{\mathbb{R}} M_2(\mathbb{C})", color=BUTTER, font_size=40).move_to((0, -2.3, 0))
        spoken = [
            "Grade zero is the scalar, one number: a size.",
            "Grade one is the vectors, sigma one, sigma two and sigma three, the Pauli matrices: a direction in space.",
            "Grade two is the bivectors, products of two different vectors, such as sigma one sigma two: an oriented "
            "plane, which generates a rotation in that plane.",
            "Grade three is the pseudoscalar, sigma one sigma two sigma three: an oriented volume. Here it equals i "
            "times the identity, so it commutes with everything and squares to minus one. It is the phase.",
        ]
        for col, sp in zip(cols, spoken):
            with self.say(sp) as b:
                self.play(FadeIn(col), run_time=b.t(0.3))
        with self.say("One plus three plus three plus one is eight: exactly the eight real numbers in a two by two "
                      "complex matrix. The grades are a complete sorting of the carrier.") as b:
            self.play(Write(count), run_time=b.t(0.4))
        self.clear_all([title])

        # --- the quaternion units are bivectors
        sq = MathTex(r"\sigma_j^2 = +1", r"\qquad", r"(\sigma_k\sigma_l)^2 = -1", r"\qquad",
                     r"e_j = -i\,\sigma_j = -\,\sigma_k\sigma_l", color=FG, font_size=42).move_to((0, 1.6, 0))
        sq[0].set_color(BLUE)
        sq[2].set_color(PEACH)
        sq[4].set_color(BUTTER)
        cyc = label("(j, k, l) cyclic:  e₁² = e₂² = e₃² = −1,  e₁e₂ = e₃", 20, DIM).move_to((0, 0.6, 0))
        with self.say("Vectors square to plus one. Bivectors square to minus one, as a quarter turn twice is a half "
                      "turn.") as b:
            self.play(FadeIn(sq[0]), run_time=b.t(0.3))
            self.play(FadeIn(sq[2]), run_time=b.t(0.3))
        with self.say("So the carrier's basis elements, e j, minus i times sigma j, are bivectors, not vectors: e "
                      "one is minus sigma two sigma three, and so on round the cycle. They square to minus one and "
                      "multiply like the quaternions.",
                      spoken="So the carrier's basis elements, e sub j equals minus i sigma sub j, are bivectors, not vectors:"
                      " e sub one equals minus sigma sub two sigma sub three, and so on round the cycle. Each e sub j "
                      "squared is minus one, and e sub one e sub two equals e sub three: they multiply like the "
                      "quaternions.") as b:
            self.play(FadeIn(sq[4]), run_time=b.t(0.4))
            self.play(FadeIn(cyc), run_time=b.t(0.25))

        # --- J by grade
        jz = MathTex(r"J=\sum_{a=0}^{3} Z_a e_a,\qquad Z_a = x_a + i\,y_a", color=FG, font_size=40).move_to((0, -0.6, 0))
        split = MathTex(r"J\;=\;", r"x_0", r"\;+\;", r"y_j\,\sigma_j", r"\;+\;", r"x_j\,e_j", r"\;+\;",
                        r"y_0\,\sigma_1\sigma_2\sigma_3", color=FG, font_size=44).move_to((0, -1.75, 0))
        for k, g in zip((1, 3, 5, 7), range(4)):
            split[k].set_color(GRADE_COLORS[g])
        tags = VGroup(*[label(n, 17, GRADE_COLORS[g]).next_to(split[k], DOWN, buff=0.3)
                        for k, g, n in zip((1, 3, 5, 7), range(4), ("Re Z₀", "Im Zⱼ", "Re Zⱼ", "Im Z₀"))])
        with self.say("Now write the current, J, with each complex coefficient Z a as x a plus i y a.",
                      spoken="Now write the current: J equals the sum, over ay from zero to three, of Z sub ay e sub ay, with "
                      "Z sub ay equal to x sub ay plus i y sub ay.") as b:
            self.play(Write(jz), run_time=b.t(0.5))
        with self.say("Then J sorts itself by grade. The real part of Z zero is the scalar. The imaginary parts of "
                      "Z one to Z three are a vector, because minus i times i sigma is sigma. The real parts of Z "
                      "one to Z three are a bivector. And the imaginary part of Z zero is the pseudoscalar.",
                      spoken="Then J sorts itself by grade: J equals x sub zero, plus y sub j sigma sub j, plus x sub j e sub "
                      "j, plus y sub zero sigma sub one sigma sub two sigma sub three. The real part of Z sub zero is "
                      "the scalar. The imaginary parts of Z sub j are a vector, because minus i times i sigma sub j is "
                      "sigma sub j. The real parts of Z sub j are a bivector. And the imaginary part of Z sub zero is "
                      "the pseudoscalar.") as b:
            self.play(Write(split), run_time=b.t(0.4))
            self.play(LaggedStart(*[FadeIn(t) for t in tags], lag_ratio=0.4), run_time=b.t(0.5))
        self.clear_all([title])

        # --- what a dot product keeps
        h = label("what a score keeps of two directions", 24, BUTTER).move_to((0, 2.75, 0))
        gp = MathTex(r"a\,b", r"\;=\;", r"a\cdot b", r"\;+\;", r"a\wedge b", r",\qquad a\wedge b = i\,(a\times b)\cdot\sigma",
                     color=FG, font_size=42).move_to((0, 1.85, 0))
        gp[2].set_color(SAGE)
        gp[4].set_color(PEACH)
        o = np.array([-4.2, -1.2, 0.0])
        th = 0.75
        q = Arrow(o, o + 2.2 * RIGHT, buff=0, color=BLUE, stroke_width=6)
        k1v = 2.0 * np.array([np.cos(th), np.sin(th), 0.0])
        k2v = 2.0 * np.array([np.cos(th), -np.sin(th), 0.0])
        k1 = Arrow(o, o + k1v, buff=0, color=PEACH, stroke_width=5)
        k2 = Arrow(o, o + k2v, buff=0, color=PEACH, stroke_width=5)
        qv = 2.2 * RIGHT
        w1 = Polygon(o, o + qv, o + qv + k1v * 0.5, o + k1v * 0.5, stroke_width=0, fill_color=PINK, fill_opacity=0.35)
        w2 = Polygon(o, o + qv, o + qv + k2v * 0.5, o + k2v * 0.5, stroke_width=0, fill_color=BLUE, fill_opacity=0.35)
        lq = label("query", 18, BLUE).next_to(q.get_end(), RIGHT, buff=0.15)
        lk1 = label("key 1", 18, PEACH).next_to(k1.get_end(), UP, buff=0.1)
        lk2 = label("key 2", 18, PEACH).next_to(k2.get_end(), DOWN, buff=0.1)
        side = VGroup(MathTex(r"q\cdot k_1 = q\cdot k_2", color=SAGE, font_size=36),
                      MathTex(r"q\wedge k_1 = -\,q\wedge k_2", color=PEACH, font_size=36),
                      label("same score; opposite turn", 20, DIM)).arrange(DOWN, buff=0.35, aligned_edge=LEFT
                                                                           ).move_to((2.6, -1.2, 0))
        with self.say("Grades are why a dot product loses information. The product of two vectors, a b, is a dot "
                      "b, a scalar, plus a wedge b, a bivector: the plane they span and which way round, equal to i "
                      "times the cross product dotted into sigma.",
                      spoken="Grades are why a dot product loses information. The product of two vectors, ay and b, written ay"
                      " b, is ay dot b, a scalar, plus ay wedge b, a bivector: the plane they span and which way round,"
                      " equal to i times the cross product of ay and b, dotted into sigma.") as b:
            self.play(FadeIn(h), Write(gp), run_time=b.t(0.5))
        with self.say("Take a query and two keys at the same angle on either side of it. Their dot products with "
                      "the query are equal, so attention scores them the same.") as b:
            self.play(FadeIn(q), FadeIn(lq), run_time=b.t(0.2))
            self.play(FadeIn(k1), FadeIn(k2), FadeIn(lk1), FadeIn(lk2), run_time=b.t(0.25))
            self.play(FadeIn(side[0]), run_time=b.t(0.2))
        with self.say("Their bivectors have opposite signs: one turns one way, the other turns back. The score keeps "
                      "grade zero and throws the bivector away.") as b:
            self.play(FadeIn(w1), FadeIn(w2), run_time=b.t(0.3))
            self.play(FadeIn(side[1]), FadeIn(side[2]), run_time=b.t(0.3))
        self.clear_all([title])

        # --- dagger is reversion; the closure; the readouts by grade
        rev = MathTex(r"X^{\dagger}:\quad", r"+1", r",\ ", r"+\sigma_j", r",\ ", r"-\,\sigma_j\sigma_k", r",\ ",
                      r"-\,\sigma_1\sigma_2\sigma_3", color=FG, font_size=42).move_to((0, 2.3, 0))
        for k, g in zip((1, 3, 5, 7), range(4)):
            rev[k].set_color(GRADE_COLORS[g])
        revn = label("the dagger reverses products: it keeps grades 0 and 1 and flips grades 2 and 3", 20, DIM
                     ).move_to((0, 1.5, 0))
        with self.say("The dagger has a grade meaning too. It reverses the order of products, so it leaves the "
                      "scalar and the vectors alone and flips the sign of the bivectors and the pseudoscalar.") as b:
            self.play(Write(rev), run_time=b.t(0.5))
            self.play(FadeIn(revn), run_time=b.t(0.25))
        cl = MathTex(r"J J^{\dagger}", r"=", r"t", r"+", r"x\,\sigma_1+y\,\sigma_2+z\,\sigma_3",
                     color=FG, font_size=46).move_to((0, 0.4, 0))
        cl[0].set_color(BUTTER)
        cl[2].set_color(SAGE)
        cl[4].set_color(BLUE)
        cln = label("Hermitian: grades 0 and 1 only, four real numbers, a spacetime vector", 20, DIM).move_to((0, -0.4, 0))
        with self.say("And the closure, J J dagger, equals its own dagger. So it has no bivector and no "
                      "pseudoscalar: only grade zero and grade one. Four real numbers, t, x, y and z: a spacetime "
                      "vector.",
                      spoken="And the closure, J J dagger, equals its own dagger. So it has no bivector and no pseudoscalar: "
                      "only grade zero and grade one. J J dagger equals t, plus x sigma sub one, plus y sigma sub two, "
                      "plus z sigma sub three: four real numbers, a spacetime vector.") as b:
            self.play(Write(cl), run_time=b.t(0.4))
            self.play(FadeIn(cln), run_time=b.t(0.25))
        reads = VGroup(
            VGroup(MathTex(r"\operatorname{tr} J J^{\dagger} = 2t", color=SAGE, font_size=34),
                   label("Born reads grade 0", 19, SAGE)).arrange(DOWN, buff=0.2),
            VGroup(MathTex(r"\det J J^{\dagger} = t^2-x^2-y^2-z^2", color=BLUE, font_size=34),
                   label("Lorentz reads grades 0 and 1", 19, BLUE)).arrange(DOWN, buff=0.2),
            VGroup(MathTex(r"\kappa:\ \text{rotations}\ -,\ \text{boosts}\ +", color=PEACH, font_size=34),
                   label("Killing reads the generators", 19, PEACH)).arrange(DOWN, buff=0.2),
        ).arrange(RIGHT, buff=0.7).move_to((0, -1.75, 0))
        with self.say("Each readout reads grades. Born takes the trace: twice the scalar, t. Lorentz takes the "
                      "determinant: t squared minus x squared minus y squared minus z squared, the light cone, built "
                      "from grades zero and one.") as b:
            self.play(FadeIn(reads[0]), run_time=b.t(0.3))
            self.play(FadeIn(reads[1]), run_time=b.t(0.3))
        with self.say("And Killing reads the generators of the transformations: the bivectors generate rotations, "
                      "and i times a bivector, which is a vector, generates boosts. The Killing form gives them "
                      "opposite signs. The next chapter counts those signs.") as b:
            self.play(FadeIn(reads[2]), run_time=b.t(0.3))
        box = SurroundingRectangle(VGroup(cl, cln), color=BUTTER, buff=0.15)
        with self.say("So a grade is the type of a number: a size, a direction, a rotation, a phase. A score that "
                      "keeps only grade zero has thrown away the other three.") as b:
            self.play(FadeIn(box), run_time=b.t(0.2))
        self.clear_all()
