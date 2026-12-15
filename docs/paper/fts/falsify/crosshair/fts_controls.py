"""Negative controls for the CrossHair contracts: deliberately FALSE statements about the same helpers.

CrossHair must report a counterexample for every `n_*` function here; run_crosshair.py counts a control as PASS
only if it does. Each control computes exactly what one contract of fts_contracts.py computes (same body function,
same concretization) and flips or weakens one printed claim in its post line; some narrow the input box with extra
pre lines so the false case is not rare. main() exhibits a concrete counterexample to each (so every control is known
to be false), checks on the contract's concrete inputs that each control's body returns what the contract returns,
and counts the inputs on which the control's post line fails (pinned).
"""
from __future__ import annotations

import inspect
import random
import sys
from collections.abc import Sequence
from fractions import Fraction

from fts_contracts import (GQ, M2, R4, Args, Fn, _audit, _blade, _born_cone, _killing_c, _pint_units,
                           _sl2_lorentz, _wedge, c_audit, c_blade, c_born_cone, c_killing_c, c_pint_units,
                           c_sl2_lorentz, c_wedge, conc, conditions, domains, g, mmul, mscal, mtr, plain, run_cases,
                           spec_audit, spec_gm, spec_grade)


def n_killing_no_trace_term(a0: int, b0: int, a1: int, b1: int, a2: int, b2: int, a3: int, b3: int,
                            c0: int, c1: int, c2: int, c3: int) -> GQ:
    """FALSE: "kappa(A, B) = 4 tr(AB) on all of gl(2, C)" (the trace term -2 tr A tr B dropped).

    pre: all(-1 <= v <= 1 for v in (a0, b0, a1, b1, a2, b2, a3, b3))
    pre: all(-2 <= v <= 2 for v in (c0, c1, c2, c3))
    post: __return__ == mtr(mscal(g(4), mmul(spec_gm(a0, b0, a1, b1, a2, b2, a3, b3), spec_gm(c0, 0, c1, 0, c2, 0, c3, 0))))
    """
    return plain(_killing_c, conc(a0, -1, 1), conc(b0, -1, 1), conc(a1, -1, 1), conc(b1, -1, 1), conc(a2, -1, 1),
                 conc(b2, -1, 1), conc(a3, -1, 1), conc(b3, -1, 1), conc(c0, -2, 2), conc(c1, -2, 2),
                 conc(c2, -2, 2), conc(c3, -2, 2))


def n_born_open_ball(t: int, x: int, y: int, z: int) -> bool:
    """FALSE: "the Born image is the open cone t > |x|" (positive definite instead of semidefinite; the null rays
    and 0 are left out).

    pre: -1 <= t <= 1 and -1 <= x <= 1 and -1 <= y <= 1 and -1 <= z <= 1
    post: __return__ == (t > 0 and t * t > x * x + y * y + z * z)
    """
    return plain(_born_cone, conc(t, -3, 3), conc(x, -3, 3), conc(y, -3, 3), conc(z, -3, 3))


def n_wedge_complex_quarter(t: int, x: int, y: int, z: int, u: int, v: int, w: int, s: int) -> tuple[M2, M2, Fraction]:
    """FALSE: "-det h = (1/4) kappa_C(A, A)" with the complex Killing form kappa_C = 4 tr(A^2) (the check script's
    own control; the true factor is 1/2, or 1/4 with the real form 8 Re tr).

    pre: all(-2 <= a <= 2 for a in (t, x, y, z, u, v, w, s))
    post: -__return__[2] == Fraction(1, 4) * 4 * mtr(mmul(__return__[0], __return__[0]))[0]
    """
    return plain(_wedge, conc(t, -2, 2), conc(x, -2, 2), conc(y, -2, 2), conc(z, -2, 2), conc(u, -2, 2), conc(v, -2, 2),
                 conc(w, -2, 2), conc(s, -2, 2))


def n_reversion_sign(mask: int) -> tuple[M2, M2, M2]:
    """FALSE: "reversion (the conjugate transpose) has sign (-1)^{k(k+1)/2} on grade k" (the Clifford-conjugation
    sign; the check script's own control).

    pre: 0 <= mask <= 7
    post: __return__[1] == mscal(g((-1) ** (spec_grade(mask) * (spec_grade(mask) + 1) // 2)), __return__[0])
    """
    return plain(_blade, conc(mask, 0, 7))


def n_sl2_fixes_time(a: int, b: int, c: int, d: int, k: int) -> R4:
    """FALSE: "Lambda(G) fixes the time axis for every G in SL(2, C)" (true only on SU(2); boosts move it).

    pre: all(-3 <= v <= 3 for v in (a, b, c, d))
    pre: a * d - b * c == 1
    pre: 0 <= k <= 3
    post: __return__[0:4] == (1, 0, 0, 0)
    """
    return plain(_sl2_lorentz, conc(a, -3, 3), conc(b, -3, 3), conc(c, -3, 3), conc(d, -3, 3), conc(k, 0, 3))


def n_audit_any_axioms(em: int, nrep: int, n0: int, m0: int, w0: int, n1: int, m1: int, w1: int, n2: int, m2_: int,
                       w2: int, rc: int, err: int) -> tuple[tuple[bool, list[str]], dict[str, list[frozenset[str]]]]:
    """FALSE: "check_axioms.audit accepts whatever axioms a cited theorem uses" (sorryAx and Lean.ofReduceBool
    allowed too), on one expected name with one report from a clean Lean run.

    pre: em == 1 and nrep == 1 and n0 == 0 and rc == 0 and err == 0
    pre: 0 <= m0 <= 31 and 0 <= w0 <= 1
    pre: all(0 <= v <= 3 for v in (n1, n2)) and all(0 <= v <= 31 for v in (m1, m2_)) and all(0 <= v <= 1 for v in (w1, w2))
    post: __return__[0][0] == spec_audit(em, [(n0, m0, w0), (n1, m1, w1), (n2, m2_, w2)][:nrep], rc, err, 31)
    """
    return plain(_audit, conc(em, 0, 15), conc(nrep, 0, 3), conc(n0, 0, 3), conc(m0, 0, 31), conc(w0, 0, 1),
                 conc(n1, 0, 3), conc(m1, 0, 31), conc(w1, 0, 1), conc(n2, 0, 3), conc(m2_, 0, 31), conc(w2, 0, 1),
                 conc(rc, 0, 1), conc(err, 0, 1))


def n_pint_no_conversion(n1: int, d1: int, u1: int, n2: int, d2: int, u2: int) -> tuple[Fraction | None, bool]:
    """FALSE: "a dimensionless ratio of two quantities is the ratio of their printed magnitudes" (unit scale factors
    such as km / m ignored).

    pre: 1 <= n1 <= 9 and 1 <= d1 <= 4 and 1 <= n2 <= 9 and 1 <= d2 <= 4
    pre: 0 <= u1 < 8 and 0 <= u2 < 8
    post: __return__[0] is None or __return__[0] == Fraction(n1, d1) / Fraction(n2, d2)
    """
    return plain(_pint_units, conc(n1, 1, 9), conc(d1, 1, 4), conc(u1, 0, 7), conc(n2, 1, 9), conc(d2, 1, 4),
                 conc(u2, 0, 7))


CONTROLS: list[str] = [name for name in list(globals()) if name.startswith("n_")]


def pre_ok(fn: Fn, args: Args, names: Sequence[str]) -> bool:
    """All pre lines of fn hold at args (fn is not called)."""
    env: dict[str, object] = dict(vars(sys.modules["fts_contracts"]))
    env.update(globals())
    env.update(zip(names, args))
    return all(eval(c, env) is True for c in conditions(fn, "pre"))  # noqa: S307 - this file's own docstrings


def post_ok(fn: Fn, args: Args, names: Sequence[str]) -> tuple[bool, object]:
    """(all post lines of fn hold at args, the return value)."""
    env: dict[str, object] = dict(vars(sys.modules["fts_contracts"]))
    env.update(globals())
    env.update(zip(names, args))
    ret = fn(*args)
    env["__return__"] = ret
    return all(eval(c, env) is True for c in conditions(fn, "post")), ret  # noqa: S307


def main() -> None:
    """Each control: a concrete counterexample, its body equal to the true contract's on the contract's inputs
    (only the post line is false), and the number of those inputs on which its post line fails."""
    ok = bad = 0

    def chk(name: str, cond: bool) -> None:
        nonlocal ok, bad
        ok += cond
        bad += not cond
        if not cond:
            print("FAIL", name)

    doms = domains(random.Random(20261214))
    table: dict[str, Fn] = {n: f for n, f in globals().items() if n.startswith("n_") and callable(f)}
    true_fn: dict[str, Fn] = {"n_killing_no_trace_term": c_killing_c, "n_born_open_ball": c_born_cone,
                              "n_wedge_complex_quarter": c_wedge, "n_reversion_sign": c_blade,
                              "n_sl2_fixes_time": c_sl2_lorentz, "n_audit_any_axioms": c_audit,
                              "n_pint_no_conversion": c_pint_units}
    cex: dict[str, Args] = {
        "n_killing_no_trace_term": (1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1),     # A = B = 1: kappa = 0, 4 tr = 8
        "n_born_open_ball": (1, 1, 0, 0),                                    # the null ray t = |x|
        "n_wedge_complex_quarter": (1, 0, 0, 0, 0, 1, 0, 0),                 # U = 1, V = sigma_x
        "n_reversion_sign": (1,),                                            # sigma_x is Hermitian
        "n_sl2_fixes_time": (2, 1, 1, 1, 0),                                 # a real boost
        "n_audit_any_axioms": (1, 1, 0, 0b01001, 0, 0, 0, 0, 0, 0, 0, 0, 0),  # propext + sorryAx is rejected
        "n_pint_no_conversion": (1, 1, 1, 1, 1, 0),                          # 1 km / 1 m = 1000
    }
    # inputs of the contract's domain on which the control's post line fails, recorded from the passing run
    expect_false = {"n_killing_no_trace_term": 25, "n_born_open_ball": 7, "n_wedge_complex_quarter": 37,
                    "n_reversion_sign": 4, "n_sl2_fixes_time": 90, "n_audit_any_axioms": 50,
                    "n_pint_no_conversion": 14}
    chk("every control has a counterexample and a true contract", sorted(table) == sorted(CONTROLS) == sorted(cex)
        == sorted(true_fn) == sorted(expect_false))
    chk("seven controls", len(CONTROLS) == 7)
    for name in CONTROLS:
        fn, names = table[name], list(inspect.signature(table[name]).parameters)
        chk(f"{name}: the counterexample meets the pre lines", pre_ok(fn, cex[name], names))
        chk(f"{name}: the counterexample violates the post line", not post_ok(fn, cex[name], names)[0])
    for name in CONTROLS:
        fn, names = table[name], list(inspect.signature(table[name]).parameters)
        cname = true_fn[name].__name__
        inputs = [a for a in doms[cname] if pre_ok(fn, a, names)]
        if name == "n_audit_any_axioms":  # the contract's random inputs rarely meet the narrowed pre lines
            inputs += [(1, 1, 0, m, w, 0, 0, 0, 0, 0, 0, 0, 0) for m in range(32) for w in (0, 1)]
        _, _, bad_pre, n_false, _ = run_cases(fn, inputs)
        agree = sum(fn(*a) == true_fn[name](*a) for a in inputs)
        chk(f"{name}: every input meets the pre lines", bad_pre == 0)
        chk(f"{name}: the body is {cname}'s on all {len(inputs)} inputs", agree == len(inputs) > 0)
        chk(f"{name}: the post line fails on {expect_false[name]} inputs (got {n_false})", n_false == expect_false[name])
    print(f"PASS {ok} / FAIL {bad}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
