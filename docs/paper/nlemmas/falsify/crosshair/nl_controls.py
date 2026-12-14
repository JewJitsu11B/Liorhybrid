"""Negative controls for the CrossHair contracts: deliberately FALSE statements about the same helpers.

CrossHair must report a counterexample for every `n_*` function here; run_crosshair.py counts a control as PASS
only if it does. Each control weakens or flips one paper statement checked in nl_contracts.py (n_farkas_never instead
shows that the accepting branch of py_farkas is reachable). main() exhibits a
concrete counterexample to each, so every control is known to be false, and checks on the contracts' concrete inputs
that each control's body computes what the true statement's body computes (only the post line is false).
"""
from __future__ import annotations

import random
import sys
from collections.abc import Sequence
from fractions import Fraction
from itertools import product

import helpers as h
from nl_contracts import (G9, Args, Fn, c_farkas_sound, c_lemma25_py, c_oy5_crit, c_prop213_ring, domains, evaluate, run_cases,
                          spec_ach, spec_affine, spec_game, spec_popcount, spec_rows, spec_sigma_def23)


def n_lemma25_drop_ii(ms: list[int], k: int) -> bool:
    """FALSE variant of Lemma 2.5: "n-lemma iff every coatom is achievable" (condition (ii), K not achievable, dropped).

    pre: 1 <= k <= 3
    pre: len(ms) <= 4
    pre: all(0 <= m < (1 << k) for m in ms)
    post: __return__ == all(spec_ach(ms, ((1 << k) - 1) ^ (1 << i)) for i in range(k))
    """
    return h.py_is_nlemma(spec_rows(ms, k), k)


def n_ring_even(n: int, twist: int) -> bool:
    """FALSE variant of Proposition 2.13: "the ring is an n-lemma iff the twist sum is even".

    pre: 2 <= n <= 4
    pre: 0 <= twist < (1 << n)
    post: __return__ == (spec_popcount(twist) % 2 == 0)
    """
    ups = [(twist >> i) & 1 for i in range(n)]
    K = list(range(n))
    X = list(product((0, 1), repeat=n))

    def sig(x: tuple[int, ...]) -> set[int]:
        return {i for i in K if x[(i + 1) % n] == (x[i] + ups[i]) % 2}
    return h.agents_is_nlemma(X, K, sig)


def n_minyan_eleven(k: int) -> bool:
    """FALSE variant of Proposition Oy.5: "critical iff |K| = 11".

    pre: 1 <= k <= 40
    post: __return__ == (k == 11)
    """
    return h.crit(k)


def n_sigma_any_affine(n: int, e: G9, x: int, a: int, b: int) -> set[str]:
    """FALSE variant of the Section 8 invariance: "σ_u is invariant under every affine map u -> a u + b, a != 0"
    (a < 0 reverses the order of payoffs).

    pre: 2 <= n <= 3
    pre: all(-4 <= v <= 4 for v in e)
    pre: 0 <= x < n
    pre: -3 <= a <= 3 and a != 0
    pre: -6 <= b <= 6
    post: __return__ == h.py_sigma(spec_game(n, e), x)
    """
    return h.py_sigma(spec_affine(spec_game(n, e), a, b), x)


def n_farkas_never(px0: int, py0: int, px1: int, py1: int, px2: int, py2: int,
                   ya0: int, yb0: int, ya1: int, yb1: int, ya2: int, yb2: int, z0: int, z1: int, z2: int) -> bool:
    """FALSE reachability control for c_farkas_sound: "helly_z3.py_farkas never accepts a certificate (d = 2, n = 3)"
    on the same input box. A counterexample shows CrossHair reaches the accepting branch that c_farkas_sound tests.

    pre: -2 <= px0 <= 2 and -2 <= py0 <= 2 and -2 <= px1 <= 2 and -2 <= py1 <= 2 and -2 <= px2 <= 2 and -2 <= py2 <= 2
    pre: -2 <= ya0 <= 2 and -2 <= yb0 <= 2 and -2 <= ya1 <= 2 and -2 <= yb1 <= 2 and -2 <= ya2 <= 2 and -2 <= yb2 <= 2
    pre: -2 <= z0 <= 2 and -2 <= z1 <= 2 and -2 <= z2 <= 2
    post: not __return__
    """
    P = [[Fraction(px0), Fraction(py0)], [Fraction(px1), Fraction(py1)], [Fraction(px2), Fraction(py2)]]
    Y = [[Fraction(ya0), Fraction(yb0)], [Fraction(ya1), Fraction(yb1)], [Fraction(ya2), Fraction(yb2)]]
    return h.py_farkas(P, Y, [Fraction(z0), Fraction(z1), Fraction(z2)])


CONTROLS: list[str] = [name for name in list(globals()) if name.startswith("n_")]


def main() -> None:
    """Each control: a concrete counterexample, its body equal to the true statement's on the contract's inputs (only
    the post line is false), and the number of inputs on which its post line fails."""
    ok = bad = 0

    def chk(name: str, cond: bool) -> None:
        nonlocal ok, bad
        ok += cond
        bad += not cond
        if not cond:
            print("FAIL", name)

    doms = domains(random.Random(20261214))
    cex: dict[str, Args] = {
        "n_lemma25_drop_ii": ([3], 2),  # σ(X) = {K}: every coatom is achievable, but this is not a 2-lemma
        "n_ring_even": (2, 0),
        "n_minyan_eleven": (10,),
        "n_sigma_any_affine": (2, (4, -3, 0, 2, 1, 0, 0, 0, 0), 0, -1, 0),  # conformity game, a = -1
        # triangle (0,0), (1,0), (0,1) with y = ((1,1), (-1,0), (0,-1)), z = (-1, 0, 0) is a valid certificate
        "n_farkas_never": (0, 0, 1, 0, 0, 1, 1, 1, -1, 0, 0, -1, -1, 0, 0),
    }
    table: dict[str, Fn] = {n: f for n, f in globals().items() if n.startswith("n_") and callable(f)}
    chk("every control has a counterexample", sorted(table) == sorted(CONTROLS) == sorted(cex))
    chk("five controls", len(CONTROLS) == 5)
    for name in CONTROLS:
        pre, post, _ = evaluate(table[name], cex[name])
        chk(f"{name}: the counterexample meets the pre lines", all(pre))
        chk(f"{name}: the counterexample violates the post line", post == [False])
    sigma_in = [(n, e, x, a, b) for n, e, x, _, b in doms["c_sec8_affine"] for a in (-3, -2, -1, 1, 2, 3)]
    farkas_in = [args[:15] for args in doms["c_farkas_sound"]]
    inputs: dict[str, Sequence[Args]] = {
        "n_lemma25_drop_ii": doms["c_lemma25_py"], "n_ring_even": doms["c_prop213_ring"],
        "n_minyan_eleven": doms["c_oy5_witness"], "n_sigma_any_affine": sigma_in, "n_farkas_never": farkas_in}
    def ring(n: int, twist: int) -> bool:
        return c_prop213_ring(n, twist)[0]

    def sigma(n: int, e: G9, x: int, a: int, b: int) -> set[str]:
        return spec_sigma_def23(spec_affine(spec_game(n, e), a, b), x)

    def farkas(px0: int, py0: int, px1: int, py1: int, px2: int, py2: int, ya0: int, yb0: int, ya1: int, yb1: int,
               ya2: int, yb2: int, z0: int, z1: int, z2: int) -> bool:
        return c_farkas_sound(px0, py0, px1, py1, px2, py2, ya0, yb0, ya1, yb1, ya2, yb2, z0, z1, z2, 0, 0, 0)

    true_body: dict[str, Fn] = {"n_lemma25_drop_ii": c_lemma25_py, "n_ring_even": ring, "n_minyan_eleven": c_oy5_crit,
                                "n_sigma_any_affine": sigma, "n_farkas_never": farkas}
    # inputs on which the control's post line fails: the ring claim is false for every twist, the minyan claim
    # at k = 10 and k = 11, the Farkas claim at the 64 copies of the triangle certificate; the other two are
    # recorded from the passing run
    expect_false = {"n_lemma25_drop_ii": 258, "n_ring_even": 28, "n_minyan_eleven": 2, "n_sigma_any_affine": 1194,
                    "n_farkas_never": 64}
    for name in CONTROLS:
        _, _, bad_pre, n_false, _ = run_cases(table[name], inputs[name])
        agree = sum(table[name](*args) == true_body[name](*args) for args in inputs[name])
        chk(f"{name}: every input meets the pre lines", bad_pre == 0)
        chk(f"{name}: the body is the true statement's on all {len(inputs[name])} inputs", agree == len(inputs[name]) > 0)
        chk(f"{name}: the post line fails on {expect_false[name]} inputs", n_false == expect_false[name])
    print(f"PASS {ok} / FAIL {bad}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
