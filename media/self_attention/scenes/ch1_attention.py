"""Chapter 1. Attention as it computes. Every number drawn comes from attention_model.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from typing import cast
from manim import (DOWN, LEFT, RIGHT, UP, Arc, Arrow, Create, DashedLine, FadeIn, FadeOut, GrowArrow,
                   Indicate, LaggedStart, Line, ManimColor, MathTex, NumberPlane, Rectangle, Square,
                   SurroundingRectangle, Text, Transform, VGroup, Write, interpolate_color)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from attention_model import TOKENS, attention, embed  # noqa: E402
from narrated import NarratedScene  # noqa: E402

from palette import BLUE, DIM, FG, PEACH, PINK, SAGE, ZERO  # noqa: E402

C_Q, C_K, C_V = BLUE, PEACH, SAGE
NEG, POS = BLUE, PINK
FONT = "DejaVu Sans"


def vcolor(x: float, scale: float) -> ManimColor:
    a = float(np.clip(x / scale, -1, 1))
    return interpolate_color(ZERO, POS, a) if a >= 0 else interpolate_color(ZERO, NEG, -a)


def column(values: np.ndarray, side: float, base: ManimColor | None = None) -> VGroup:
    sc = float(np.max(np.abs(values))) or 1.0
    cells = VGroup()
    for n, x in enumerate(values):
        c = vcolor(float(x), sc) if base is None else interpolate_color(ZERO, base, 0.25 + 0.75 * abs(float(x)) / sc)
        sq = Square(side, stroke_width=0.6, stroke_color=DIM, fill_color=c, fill_opacity=1)
        sq.move_to(DOWN * n * side)
        cells.add(sq)
    return cells


def label(s: str, size: float = 22, color: ManimColor = FG) -> Text:
    return Text(s, font=FONT, font_size=size, color=color)


class Chapter1(NarratedScene):
    def construct(self) -> None:
        r = attention(embed(len(TOKENS)))
        x = embed(len(TOKENS))
        n = len(TOKENS)
        title = label("1 · Attention as it computes", 26, DIM).to_corner(UP + LEFT)
        self.add(title)

        # --- tokens -> vectors
        xs = np.linspace(-5.0, 0.0, n)
        toks = VGroup(*[label(t, 28).move_to((float(xs[i]), 2.6, 0.0)) for i, t in enumerate(TOKENS)])
        cols = VGroup(*[column(x[i], 0.22).move_to((float(xs[i]), 0.9, 0.0)) for i in range(n)])
        with self.say("A transformer reads text as a sequence of tokens, and each token becomes a vector.") as b:
            self.play(LaggedStart(*[FadeIn(t, shift=DOWN * 0.2) for t in toks], lag_ratio=0.15), run_time=b.t(0.45))
            self.play(LaggedStart(*[FadeIn(c) for c in cols], lag_ratio=0.1), run_time=b.t(0.45))

        # --- q, k, v
        qkv = VGroup()
        for i in range(n):
            g = VGroup(column(r["q"][i], 0.18, C_Q), column(r["k"][i], 0.18, C_K), column(r["v"][i], 0.18, C_V))
            g.arrange(RIGHT, buff=0.04).move_to((float(xs[i]), -1.35, 0.0))
            qkv.add(g)
        keys = VGroup(label("query", 20, C_Q), label("key", 20, C_K), label("value", 20, C_V)
                      ).arrange(RIGHT, buff=0.5).move_to((-2.5, -2.55, 0))
        with self.say("From each vector it makes three: a query, a key, and a value.") as b:
            self.play(LaggedStart(*[FadeIn(g, shift=DOWN * 0.2) for g in qkv], lag_ratio=0.1), run_time=b.t(0.55))
            self.play(FadeIn(keys), run_time=b.t(0.3))

        eq = MathTex(r"q = x\,W_Q,\quad k = x\,W_K,\quad v = x\,W_V", color=FG, font_size=40).move_to((3.6, 2.6, 0))
        with self.say("Each of the three is the token's row vector x, multiplied on the right by its own learned "
                      "matrix: W_Q for the query q, W_K for the key k, and W_V for the value v.",
                      spoken="Each of the three is the token's vector multiplied by its own learned matrix: the query matrix "
                      "gives the query, the key matrix gives the key, and the value matrix gives the value.") as b:
            self.play(Write(eq), run_time=b.t(0.7))

        # --- score grid
        side = 0.62
        origin = np.array([2.2, 1.4, 0])
        grid = VGroup()
        sc = float(np.max(np.abs(r["scores"])))
        for i in range(n):
            for j in range(n):
                sq = Square(side, stroke_width=0.8, stroke_color=DIM,
                            fill_color=vcolor(float(r["scores"][i, j]), sc), fill_opacity=1)
                sq.move_to(origin + RIGHT * j * side + DOWN * i * side)
                grid.add(sq)
        rows = VGroup(*[label(t, 18, C_Q).next_to(grid[i * n], LEFT, buff=0.12) for i, t in enumerate(TOKENS)])
        colsl = VGroup(*[label(t, 18, C_K).next_to(grid[j], UP, buff=0.12) for j, t in enumerate(TOKENS)])
        dot = MathTex(r"\frac{q_i\cdot k_j}{\sqrt{d}}", color=FG, font_size=40).move_to((5.6, 2.75, 0))
        with self.say("The score of token i for token j is the dot product of query i with key j, divided by the "
                      "square root of d, the length of these vectors.",
                      spoken="The score between two tokens is the dot product of the first token's query with the second "
                      "token's key, divided by the square root of the vector length.") as b:
            self.play(FadeOut(eq), FadeIn(dot), run_time=b.t(0.25))
            self.play(FadeIn(rows), FadeIn(colsl), run_time=b.t(0.2))
            self.play(LaggedStart(*[FadeIn(c, scale=0.6) for c in grid], lag_ratio=0.02), run_time=b.t(0.45))

        with self.say("That gives a grid of scores: each row says how much one token attends to each of the others.") as b:
            row_box = SurroundingRectangle(VGroup(*grid[3 * n:4 * n]), color=C_Q, buff=0.03)
            self.play(Create(row_box), run_time=b.t(0.3))
            self.play(Indicate(rows[3], color=C_Q), run_time=b.t(0.3))
            self.play(FadeOut(row_box), run_time=b.t(0.15))

        # --- causal mask
        masked = [grid[i * n + j] for i in range(n) for j in range(n) if j > i]
        with self.say("In a language model a token may only look backward, so everything above the diagonal "
                      "is masked out.") as b:
            diag = DashedLine(grid[0].get_corner(UP + LEFT), grid[-1].get_corner(DOWN + RIGHT), color=FG)
            self.play(Create(diag), run_time=b.t(0.3))
            self.play(*[c.animate.set_fill(ManimColor("#2a2a35"), 1).set_stroke(DIM, 0.4) for c in masked],
                      run_time=b.t(0.4))
            self.play(FadeOut(diag), run_time=b.t(0.1))

        # --- softmax
        W = r["weights"]
        sums = VGroup(*[MathTex(r"\textstyle\sum = 1", color=DIM, font_size=26)
                        .next_to(grid[i * n + n - 1], RIGHT, buff=0.15) for i in range(n)])
        with self.say("Softmax turns each row of scores into weights that are positive and add up to one.",
                      spoken="Soft max turns each row of scores into weights. Take the exponential of every score in the row, "
                      "then divide each one by the sum of all the exponentials in that row. Every weight comes out "
                      "positive, and each row adds up to one.") as b:
            anims = []
            for i in range(n):
                for j in range(i + 1):
                    anims.append(grid[i * n + j].animate.set_fill(interpolate_color(ZERO, C_Q, float(W[i, j]) ** 0.6), 1))
            self.play(*anims, run_time=b.t(0.5))
            self.play(LaggedStart(*[FadeIn(s) for s in sums], lag_ratio=0.1), run_time=b.t(0.35))

        # --- weighted sum of values
        i0 = n - 1
        out = column(r["out"][i0], 0.22, C_V).move_to((-2.5, -3.1, 0))
        ylab = MathTex(r"y_i=\sum_{j\le i} w_{ij}\,v_j", color=FG, font_size=38).move_to((4.4, -2.75, 0))
        with self.say("The output yᵢ for token i is a weighted sum: each value vⱼ, times its weight wᵢⱼ, added "
                      "up over every token j up to and including i.",
                      spoken="The output for a token is a weighted sum: the value of each token up to and including this one, "
                      "times its weight, all added together.") as b:
            hl = SurroundingRectangle(VGroup(*grid[i0 * n:(i0 + 1) * n]), color=C_V, buff=0.03)
            self.play(Create(hl), FadeOut(dot), FadeOut(keys), FadeIn(ylab), run_time=b.t(0.3))
            arrows = VGroup(*[Arrow(qkv[j][2].get_bottom(), out.get_top(), buff=0.08, color=C_V,
                                    stroke_width=1 + 7 * float(W[i0, j]), max_tip_length_to_length_ratio=0.06)
                              for j in range(n)])
            self.play(LaggedStart(*[GrowArrow(cast(Arrow, a)) for a in arrows], lag_ratio=0.08), FadeIn(out), run_time=b.t(0.5))
        self.play(FadeOut(VGroup(hl, arrows, out, ylab, sums)), run_time=0.5)

        # --- KV cache grows
        cache = VGroup()
        for i in range(n):
            pair = VGroup(Rectangle(width=0.42, height=0.22, fill_color=C_K, fill_opacity=0.8, stroke_width=0),
                          Rectangle(width=0.42, height=0.22, fill_color=C_V, fill_opacity=0.8, stroke_width=0)
                          ).arrange(DOWN, buff=0.04)
            cache.add(pair)
        cache.arrange(RIGHT, buff=0.2).move_to((3.75, -2.75, 0))
        clab = label("KV cache", 20, DIM).next_to(cache, LEFT, buff=0.3)
        with self.say("As the text grows, the keys and values are kept in a cache. The memory is a list that grows "
                      "with the context.") as b:
            self.play(FadeIn(clab), run_time=b.t(0.1))
            self.play(LaggedStart(*[FadeIn(p, shift=RIGHT * 0.3) for p in cache], lag_ratio=0.25), run_time=b.t(0.6))
            mem = label("memory = a list, length n", 20, FG).next_to(cache, DOWN, buff=0.22)
            self.play(FadeIn(mem), run_time=b.t(0.2))

        self.play(FadeOut(VGroup(grid, rows, colsl, toks, cols, qkv, cache, clab, mem)), run_time=0.8)

        # --- RoPE
        plane = NumberPlane(x_range=[-3, 3, 1], y_range=[-3, 3, 1], x_length=5.2, y_length=5.2,
                            background_line_style={"stroke_color": ManimColor("#23233a"), "stroke_width": 1}
                            ).move_to((-3.6, -0.4, 0))
        o = plane.c2p(0, 0)
        qv = np.array([2.3, 0.5]); kv = np.array([1.6, 1.7]); th = 0.35

        def rot(v: np.ndarray, a: float) -> np.ndarray:
            return np.array([np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1]])

        def arrow(v: np.ndarray, c: ManimColor) -> Arrow:
            return Arrow(o, plane.c2p(*v), buff=0, color=c, stroke_width=5)

        aq, ak = arrow(qv, C_Q), arrow(kv, C_K)
        with self.say("Position enters through rotary encoding: each two-dimensional slice of the query and the key "
                      "is rotated by an angle proportional to its position.") as b:
            self.play(Create(plane), run_time=b.t(0.2))
            self.play(GrowArrow(aq), GrowArrow(ak), run_time=b.t(0.2))
            i_pos, j_pos = 2, 5
            self.play(Transform(aq, arrow(rot(qv, i_pos * th), C_Q)), Transform(ak, arrow(rot(kv, j_pos * th), C_K)),
                      run_time=b.t(0.45))
            tags = VGroup(MathTex(r"R_i\,q", color=C_Q, font_size=34).move_to(plane.c2p(*(rot(qv, i_pos * th) * 1.15))),
                          MathTex(r"R_j\,k", color=C_K, font_size=34).move_to(plane.c2p(*(rot(kv, j_pos * th) * 1.15))))
            self.play(FadeIn(tags), run_time=b.t(0.1))

        ident = MathTex(r"\langle R_i\,q,\;R_j\,k\rangle \;=\; \langle q,\;R_{j-i}\,k\rangle",
                        color=FG, font_size=46).move_to((2.9, 1.6, 0))
        with self.say("Rᵢ is the rotation for position i. Rotate the query by Rᵢ and the key by Rⱼ: their dot "
                      "product equals the dot product of the unrotated query with the key rotated by Rⱼ₋ᵢ alone. "
                      "Only the difference of the positions, the offset, survives.",
                      spoken="Each position has its own rotation. Rotate the query by its position's rotation, and the key by "
                      "its position's rotation. Their dot product equals the dot product of the unrotated query with "
                      "the key rotated by the difference of the two positions alone. Only the offset between the "
                      "positions survives.") as b:
            self.play(Write(ident), run_time=b.t(0.35))
            shift = 3
            self.play(Transform(aq, arrow(rot(qv, (i_pos + shift) * th), C_Q)),
                      Transform(ak, arrow(rot(kv, (j_pos + shift) * th), C_K)), FadeOut(tags), run_time=b.t(0.35))
            same = label("both shifted by 3: same angle, same score", 21, DIM).next_to(ident, DOWN, buff=0.4)
            self.play(FadeIn(same), run_time=b.t(0.15))

        with self.say("Keep that identity in mind. It is a statement about transport, and we will come back to it.") as b:
            box = SurroundingRectangle(ident, color=C_Q, buff=0.18)
            self.play(Create(box), run_time=b.t(0.3))
            note = label("transport along a line: flat, and the steps commute", 20, C_Q).next_to(box, DOWN, buff=1.0)
            self.play(FadeIn(note), run_time=b.t(0.3))
        self.wait(0.6)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
