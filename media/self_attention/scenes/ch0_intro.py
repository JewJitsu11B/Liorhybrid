"""Chapter 0. The carrier and the law: an introduction to the poster and how it maps onto modern AI.

Origin (two definitions), the biquaternionic carrier, the source current, the causal accumulation law (CAL)
with its one alpha, the necessity chain (requirement -> structure -> AI analogy), the lift from softmax
attention (with J' = J-dagger), the closure and its three readouts, and the road map of the chapters.
"""
from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from manim import (DOWN, LEFT, RIGHT, UP, FadeIn, FadeOut, LaggedStart, Line, ManimColor, MathTex, Mobject,
                   SurroundingRectangle, Text, VGroup, Write)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from narrated import NarratedScene  # noqa: E402
from palette import BLUE, BUTTER, DIM, FG, LAVENDER, PEACH, PINK, SAGE  # noqa: E402

FONT = "DejaVu Sans"


def label(s: str, size: float = 22, color: ManimColor = FG) -> Text:
    return Text(s, font=FONT, font_size=size, color=color)


CHAIN = [
    ("track state evolution", "J(x), the source current", "transformer-like query"),
    ("compare states at different points", "Π(x, x′), bitensor transport", "geometric attention"),
    ("comparison must respect geometry", "P(x, x′), parallel propagators", "relative position encoding"),
    ("states must live in some space", "Φ, P: fibre and its holonomy", "latent state geometry"),
    ("history must fade appropriately", "k(τ; x, x′), memory kernel", "SSM-like memory"),
    ("causal structure must be enforced", "J⁻(x), the past light cone", "causal attention mask"),
    ("accumulate the past", "the integral over J⁻(x)", "recurrent, continuous memory"),
    ("respect the symmetries", "invariants of the algebra", "structured models, precompute"),
]

LIFT = [
    ("token index i, mask j ≤ i", "event x, causal past J⁻(x)"),
    ("softmax-weighted sum over j", "integral over J⁻(x) with kernel k; α weighs present vs memory"),
    ("RoPE", "transport P(x, x′): RoPE is a flat abelian connection on a line"),
    ("value vⱼ ∈ ℝᵈ", "carrier J(x′) ∈ M₂(ℂ), carried to x by P"),
    ("score ⟨q, k⟩ ∈ ℝ", "closure J J′ = J J†: the whole product, a Hermitian matrix"),
    ("“self”", "the closure re-entering the law as the current"),
]

ROADMAP = [
    ("1", "attention as it stands"),
    ("2", "the map of architectures"),
    ("3", "what the dot product throws away"),
    ("4", "grades: what a multivector carries"),
    ("5", "Sylvester's law and the light cone"),
    ("6", "holonomy: memory in the transport"),
    ("7", "the forced nonlinearity"),
]


def table(rows: Sequence[tuple[str, ...]], heads: tuple[str, ...], widths: list[float], colors: list[ManimColor],
          top: float, row_h: float, size: float = 17) -> tuple[VGroup, list[VGroup]]:
    x0 = -sum(widths) / 2
    head = VGroup()
    for k, (h, w) in enumerate(zip(heads, widths)):
        t = label(h, size, DIM)
        head.add(t.move_to((x0 + sum(widths[:k]) + 0.08 + t.width / 2, top, 0.0)))
    rule = Line((x0, top - row_h * 0.5, 0), (x0 + sum(widths), top - row_h * 0.5, 0), color=DIM, stroke_width=1.2)
    head.add(rule)
    out: list[VGroup] = []
    for r, row in enumerate(rows):
        g = VGroup()
        for k, (s, w) in enumerate(zip(row, widths)):
            t = label(s, size, colors[k])
            if t.width > w - 0.15:
                t.scale_to_fit_width(w - 0.15)
            g.add(t.move_to((x0 + sum(widths[:k]) + 0.08 + t.width / 2, top - row_h * (r + 1), 0.0)))
        out.append(g)
    return head, out


class Chapter0(NarratedScene):
    def clear_all(self, keep: list[Mobject] | None = None) -> None:
        keep = keep or []
        self.play(*[FadeOut(m) for m in self.mobjects if m not in keep], run_time=0.5)

    def construct(self) -> None:
        big = label("Field-theoretic self-attention", 44, FG).move_to((0, 0.6, 0))
        sub = label("0 · The carrier and the law", 28, DIM).next_to(big, DOWN, buff=0.4)
        with self.say("Field-theoretic self-attention. Before the chapters, the pieces, and why each one is there.") as b:
            self.play(FadeIn(big), run_time=b.t(0.4))
            self.play(FadeIn(sub), run_time=b.t(0.3))
        self.clear_all()
        title = label("0 · The carrier and the law", 26, DIM).to_corner(UP + LEFT)
        self.add(title)

        # --- origin
        d1 = VGroup(label("Definition 1.", 26, BUTTER), label("Information := distinguishability of physical states.", 26, FG)
                    ).arrange(RIGHT, buff=0.25)
        d2 = VGroup(label("Definition 2.", 26, BUTTER), label("Causality := change in physical state, and its rate.", 26, FG)
                    ).arrange(RIGHT, buff=0.25)
        defs = VGroup(d1, d2).arrange(DOWN, buff=0.6, aligned_edge=LEFT).move_to((0, 0.6, 0))
        note = label("change: a difference between states along an ordered evolution", 20, DIM).next_to(defs, DOWN, buff=0.7)
        with self.say("It starts from two definitions. Information is the distinguishability of physical states. "
                      "Causality is change in physical state, including its rate of change.") as b:
            self.play(FadeIn(d1), run_time=b.t(0.3))
            self.play(FadeIn(d2), run_time=b.t(0.3))
        with self.say("So change is distinguishability ordered in time, and observing means a physical difference, "
                      "not a conscious observer.") as b:
            self.play(FadeIn(note), run_time=b.t(0.4))
        self.clear_all([title])

        # --- carrier
        h1 = label("the biquaternionic carrier", 26, BUTTER).move_to((0, 2.6, 0))
        car = MathTex(r"\mathbb{B}\;\cong\; M_2(\mathbb{C})\;\cong\; C\ell(3,0),\qquad e_0 = 1,\quad e_j = -i\,\sigma_j",
                      color=FG, font_size=46).move_to((0, 1.4, 0))
        c1 = label("one object: a two by two complex matrix, eight real numbers", 22, DIM).move_to((0, 0.3, 0))
        with self.say("Everything is carried by one object, the carrier. It is a biquaternion: a two by two complex "
                      "matrix, which is the same algebra as the Clifford algebra of three-dimensional space. Its basis "
                      "is the identity, e zero, and three quaternion units, e j, each minus i times a Pauli matrix.",
                      spoken="Everything is carried by one object, the carrier. It is a biquaternion: a two by two "
                      "complex matrix, which is the same algebra as the Clifford algebra of three-dimensional space. "
                      "Its basis is the identity, e zero, and three quaternion units, e one to e three, each minus i "
                      "times a Pauli matrix.") as b:
            self.play(FadeIn(h1), run_time=b.t(0.15))
            self.play(Write(car), run_time=b.t(0.5))
            self.play(FadeIn(c1), run_time=b.t(0.2))

        # --- source current
        h2 = label("the source current", 26, BUTTER).move_to((0, -0.7, 0))
        cur = MathTex(r"J(x)=\sum_{a=0}^{3} Z_a(x)\,e_a,\qquad Z_a = A_a\,e^{-H_a/\tau_E} + B_a\,e^{iS_a/\hbar_{\rm eff}},"
                      r"\qquad A_a+B_a=1", color=FG, font_size=40).move_to((0, -1.8, 0))
        cur.scale_to_fit_width(min(cur.width, 13.0))
        with self.say("At each event x, the source current, J of x, has four complex components, one for each basis "
                      "element. Each component mixes a decaying part, e to the minus H over tau, with an oscillating "
                      "part, e to the i S over h bar, and the two weights add up to one.",
                      spoken="At each event, x, the source current, J of x, is a sum of four complex components, Z zero to Z "
                      "three, each times its basis element, e zero to e three. Each component mixes a decaying part, e "
                      "to the minus H over tau, with weight A, and an oscillating part, e to the i S over h bar, with "
                      "weight B, and the two weights, A and B, add up to one.") as b:
            self.play(FadeIn(h2), run_time=b.t(0.15))
            self.play(Write(cur), run_time=b.t(0.6))
        self.clear_all([title])

        # --- CAL
        h3 = label("the causal accumulation law (CAL)", 26, BUTTER).move_to((0, 2.6, 0))
        cal = MathTex(r"T(x)", r"=", r"\alpha\,J(x)", r"\;-\;(1-\alpha)", r"\int_{J^-(x)}", r"k(\tau;x,x')",
                      r"\,\Pi(x,x')\,", r"P^{\otimes 4}(x,x')\,", r"\Phi(x)\,P(x,x')\,", r"J(x')\,d^4x'",
                      color=FG, font_size=44).move_to((0, 1.3, 0))
        cal.scale_to_fit_width(min(cal.width, 13.0))
        tags = VGroup(
            label("present source", 17, SAGE).next_to(cal[2], DOWN, buff=0.45),
            label("causal past", 17, BUTTER).next_to(cal[4], DOWN, buff=1.4),
            label("history kernel", 17, PEACH).next_to(cal[5], DOWN, buff=0.95),
            label("slot coupling", 17, LAVENDER).next_to(cal[6], DOWN, buff=0.45),
            label("spacetime transport to x", 17, BLUE).next_to(cal[7], DOWN, buff=0.95),
            label("internal channel action", 17, PINK).next_to(cal[8], DOWN, buff=0.45),
            label("past carrier", 17, SAGE).next_to(cal[9], DOWN, buff=0.95))
        idx = label("indices suppressed; the poster writes every slot", 17, DIM).move_to((0, -1.0, 0))
        with self.say("The causal accumulation law, CAL, says what arrives at an event. Alpha times the present "
                      "source, minus one minus alpha times the whole causal past: every past carrier, weighed by a "
                      "history kernel in proper time, coupled across slots, transported through spacetime to the "
                      "present, and acted on in its internal channel.",
                      spoken="The causal accumulation law, C A L, says what arrives at an event, T of x. It is alpha times the"
                      " present source, J of x, minus, one minus alpha, times an integral over the causal past of x: "
                      "every past carrier, J of x prime, weighed by a history kernel in proper time, coupled across "
                      "slots, transported through spacetime to the present, and acted on in its internal channel.") as b:
            self.play(FadeIn(h3), run_time=b.t(0.1))
            self.play(Write(cal), run_time=b.t(0.4))
            self.play(LaggedStart(*[FadeIn(x) for x in tags], lag_ratio=0.3), FadeIn(idx), run_time=b.t(0.4))
        alpha = MathTex(r"\alpha = \tfrac{2\theta}{\pi}\in[0,1)\cup(1,2]", color=BUTTER, font_size=42).move_to((0, -1.8, 0))
        al2 = label("α = 1 excluded;  Schrödinger's equation emerges as α → 1⁻;  one parameter, no second weight",
                    19, DIM).move_to((0, -2.65, 0))
        with self.say("One alpha. Alpha is two theta over pi, with theta a phase angle. Alpha equal to one is "
                      "excluded, and Schrödinger's equation emerges as alpha approaches one from below. The weight "
                      "and the order of the accumulation integral are the same parameter: there is no second weight.",
                      spoken="One alpha. Alpha is two theta over pi, with theta a phase angle, so alpha runs from zero to two."
                      " Alpha equal to one is excluded, and Schrödinger's equation emerges as alpha approaches one from"
                      " below. The weight, and the order of the accumulation integral, are the same parameter: there is"
                      " no second weight.") as b:
            self.play(Write(alpha), run_time=b.t(0.35))
            self.play(FadeIn(al2), run_time=b.t(0.3))
        self.clear_all([title])

        # --- necessity chain
        h4 = label("the necessity chain: each element is forced by a modelling requirement", 24, BUTTER).move_to((0, 2.75, 0))
        head, rows = table(CHAIN, ("requirement", "structure", "AI analogy"), [4.6, 4.6, 4.1], [FG, SAGE, BLUE],
                           top=2.05, row_h=0.56)
        self.play(FadeIn(h4), FadeIn(head), run_time=0.6)
        spoken_rows = [
            "To track how a state evolves, you need a source current: in AI terms, a context-dependent query.",
            "To compare states at different points, you need a transport between them: geometric attention.",
            "For that comparison to respect geometry, you need parallel propagators: relative position "
            "encoding, in curved space.",
            "States must live in some space: an internal fibre, with its holonomy. That is a latent state geometry.",
            "History must fade at the right rate: a memory kernel in proper time, as in state space models.",
            "Causal structure must be enforced: integrate over the past light cone. That is the causal mask.",
            "The integral itself is a recurrent memory: an incremental update of the state.",
            "And the symmetries of the algebra let you precompute, with smaller vectors.",
        ]
        for g, sp in zip(rows, spoken_rows):
            with self.say(sp) as b:
                self.play(FadeIn(g), run_time=b.t(0.35))
        self.clear_all([title])

        # --- the lift
        h5 = label("the lift from softmax attention", 24, BUTTER).move_to((0, 2.85, 0))
        att = MathTex(r"y_i=\sum_{j\le i}\mathrm{softmax}_j\!\Big(\tfrac{1}{\sqrt d}\langle W_Q x_i,\,W_K x_j\rangle\Big)W_V x_j",
                      color=FG, font_size=38).move_to((0, 2.05, 0))
        head2, rows2 = table(LIFT, ("standard attention", "lifted (CAL)"), [3.9, 8.6], [DIM, FG], top=1.1, row_h=0.54)
        with self.say("Now set standard attention beside it. Each output is a softmax-weighted sum of values, over the "
                      "tokens up to i, weighted by the scaled dot product of a query and a key.",
                      spoken="Now set standard attention beside it. For each token, the output is a sum over that token and "
                      "every earlier token. Each earlier token contributes its value, which is its input multiplied by "
                      "the value matrix. How much it contributes is set by soft max applied to a score. The score is "
                      "the dot product of this token's query, its input multiplied by the query matrix, with the "
                      "earlier token's key, its input multiplied by the key matrix, divided by the square root of the "
                      "vector length.") as b:
            self.play(FadeIn(h5), Write(att), run_time=b.t(0.6))
            self.play(FadeIn(head2), run_time=b.t(0.2))
        lift_spoken = [
            "The token index and its mask become an event and its causal past.",
            "The softmax sum becomes the integral over the past, with a memory kernel, and alpha weighing the "
            "present against the memory.",
            "Rotary position encoding becomes a transport, P. Rotary encoding is the special case of a flat, "
            "abelian connection on a line.",
            "The value becomes a carrier at the past event, carried to the present by P.",
            "The score becomes the closure.",
            "And the self in self-attention is the closure re-entering the law as the current.",
        ]
        for g, sp in zip(rows2, lift_spoken):
            with self.say(sp) as b:
                self.play(FadeIn(g), run_time=b.t(0.35))
        hl = SurroundingRectangle(rows2[4], color=BUTTER, buff=0.08)
        jj = MathTex(r"Q\to J,\qquad K^{\top}\to J' = J^{\dagger},\qquad QK^{\top}\to J J'=J J^{\dagger}",
                     color=BUTTER, font_size=40).move_to((0, -2.75, 0))
        with self.say("Query and key are one type, as J and J prime are, and J prime is J dagger. The lift sends Q to "
                      "J, and K transpose to J prime, which is J dagger. So Q K transpose goes to J J dagger: the whole "
                      "product, a Hermitian matrix, not only its scalar part.",
                      spoken="Query and key are one type, as J and J prime are, and J prime is J dagger. The lift "
                      "sends Q to J, and K transpose to J prime, which is J dagger. So Q K transpose goes to J times J "
                      "dagger: the whole product, a Hermitian matrix, not only its scalar part.") as b:
            self.play(FadeIn(hl), run_time=b.t(0.15))
            self.play(Write(jj), run_time=b.t(0.5))
        self.clear_all([title])

        # --- closure and readouts
        h6 = label("one closure, three readouts", 26, BUTTER).move_to((0, 2.6, 0))
        top = MathTex(r"c(J) = J J^{\dagger}\in\mathrm{Herm}(2)", color=BUTTER, font_size=50).move_to((0, 1.5, 0))
        reads = VGroup(
            VGroup(MathTex(r"\operatorname{tr}", color=SAGE, font_size=44), label("Born", 24, SAGE)).arrange(DOWN, buff=0.2),
            VGroup(MathTex(r"\det", color=BLUE, font_size=44), label("Lorentz", 24, BLUE)).arrange(DOWN, buff=0.2),
            VGroup(MathTex(r"\kappa", color=LAVENDER, font_size=44), label("Killing", 24, LAVENDER)).arrange(DOWN, buff=0.2),
        ).arrange(RIGHT, buff=2.2).move_to((0, -0.3, 0))
        lines = VGroup(*[Line(top.get_bottom(), r.get_top(), color=DIM, buff=0.15) for r in reads])
        forced = label("forced, not chosen: no equivariant linear map exists; one quadratic map does, up to scale", 20, DIM).move_to((0, -2.0, 0))
        with self.say("From that closure come three readouts: Born from the trace, Lorentz from the determinant, and "
                      "Killing from the Lie algebra. And the closure itself is forced, not chosen: no linear map "
                      "respects the symmetries, and exactly one quadratic map does, up to scale.",
                      spoken="The closure, c of J, is J times J dagger, a two by two Hermitian matrix. From that closure come "
                      "three readouts: Born from the trace, Lorentz from the determinant, and Killing from the Lie "
                      "algebra. And the closure itself is forced, not chosen: no linear map respects the symmetries, "
                      "and exactly one quadratic map does, up to scale.") as b:
            self.play(FadeIn(h6), Write(top), run_time=b.t(0.3))
            self.play(LaggedStart(*[FadeIn(VGroup(ln, r)) for ln, r in zip(lines, reads)], lag_ratio=0.3), run_time=b.t(0.35))
            self.play(FadeIn(forced), run_time=b.t(0.2))
        self.clear_all([title])

        # --- tested against physics, and the road map
        tests = VGroup(*[label(s, 22, c) for s, c in [
            ("Aharonov–Bohm: transport and interference", LAVENDER), ("Born: measurement structure", SAGE),
            ("Bell: correlation and composition", PINK), ("Lorentz: causal geometry", BLUE),
            ("strong CP: structural inheritance", PEACH)]]).arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to((-3.2, 0.3, 0))
        th = label("tested against reality", 24, BUTTER).next_to(tests, UP, buff=0.45)
        road = VGroup(*[VGroup(label(n, 22, BUTTER), label(s, 22, FG)).arrange(RIGHT, buff=0.3) for n, s in ROADMAP]
                      ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to((3.6, 0.1, 0))
        rh = label("the chapters", 24, BUTTER).next_to(road, UP, buff=0.45)
        with self.say("The structure is tested against five pieces of physics: Aharonov–Bohm transport, Born "
                      "measurement, Bell correlation, Lorentz causal geometry, and strong CP inheritance.",
                      spoken="The structure is tested against five pieces of physics: Aharonov Bohm transport, Born "
                      "measurement, Bell correlation, Lorentz causal geometry, and strong CP inheritance.") as b:
            self.play(FadeIn(th), run_time=b.t(0.15))
            self.play(LaggedStart(*[FadeIn(x) for x in tests], lag_ratio=0.25), run_time=b.t(0.7))
        with self.say("The chapters take it apart in order: attention as it stands, the map of architectures, what the "
                      "dot product throws away, grades, Sylvester's law and the light cone, holonomy, and the forced "
                      "nonlinearity.") as b:
            self.play(FadeIn(rh), run_time=b.t(0.1))
            self.play(LaggedStart(*[FadeIn(x) for x in road], lag_ratio=0.2), run_time=b.t(0.8))
        self.play(FadeOut(VGroup(tests, th, road, rh)), run_time=0.6)
