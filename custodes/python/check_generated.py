#!/usr/bin/env python3
"""Property checks on generated systems (Hypothesis, derandomized): for random square ℚ matrices,
singular and nonsingular, the producers either refuse or return certificates whose claims hold, and
every certificate decodes and emits. Claims are checked in sympy, by routes that share no code with
the producers:

  nonsingular  Q.det (pivoted LU): d = det A (Bareiss); P A = L U with P rebuilt from the swaps,
               L unit lower, U upper.  Q.inverse: A B = 1.  Q.unique_solve: A x = b.
               Q.singular is refused.
  singular     Q.singular: x != 0, A x = 0, det A = 0.  Q.det and Q.inverse are refused.

The kernel is not run here (G6 runs this file in an isolated copy); G5 sends seeded generated
certificates through the kernel and the corruption suite.
Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0."""
import random
import sys
from fractions import Fraction as F
from pathlib import Path

import sympy as sp
from hypothesis import HealthCheck, given, settings, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import emit, gen, schema, specs  # noqa: E402

PASS = FAIL = 0
FAILS: list[str] = []


def ok(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        FAILS.append(name)


def q(s):
    v = schema.dec_q(s)
    return sp.Rational(v.numerator, v.denominator)


def smat(M):
    return sp.Matrix([[q(x) if isinstance(x, str) else sp.Rational(x.numerator, x.denominator) for x in r]
                      for r in M])


def refused(spec_id, *args):
    try:
        specs.produce(spec_id, *args)
    except (ZeroDivisionError, ValueError):
        return True
    return False


def emits(cert):
    src, name = emit.emit(cert)
    return name.endswith(".result") and "theorem result" in src


@settings(max_examples=300, derandomize=True, deadline=None, database=None,
          suppress_health_check=list(HealthCheck))
@given(st.randoms(use_true_random=False), st.integers(1, 6), st.sampled_from(gen.KINDS))
def prop(rng, n, kind):
    A = gen.rand_matrix(rng, n, kind)
    S = smat(A)
    tag = f"{kind} n={n} A={[[str(x) for x in r] for r in A]}"
    if kind == "singular":
        ok(f"{tag}: sympy says singular", S.det(method="bareiss") == 0)
        c = specs.produce("Q.singular", A)
        x = sp.Matrix([q(v) for v in c["data"]["x"]])
        ok(f"{tag}: singular x != 0", any(v != 0 for v in x))
        ok(f"{tag}: singular A x = 0", S * x == sp.zeros(n, 1))
        ok(f"{tag}: singular emits", emits(c))
        ok(f"{tag}: Q.det refused", refused("Q.det", A))
        ok(f"{tag}: Q.inverse refused", refused("Q.inverse", A))
        return
    ok(f"{tag}: sympy says nonsingular", S.det(method="bareiss") != 0)
    c = specs.produce("Q.det", A)
    d = c["data"]
    L, U = smat(d["L"]), smat(d["U"])
    perm = list(range(n))
    for i, j in d.get("swaps", []):
        perm[i], perm[j] = perm[j], perm[i]
    PA = sp.Matrix([list(S.row(perm[i])) for i in range(n)])
    ok(f"{tag}: det = Bareiss", q(d["d"]) == S.det(method="bareiss"))
    ok(f"{tag}: P A = L U", PA == L * U)
    ok(f"{tag}: L unit lower", all(L[i, j] == (1 if i == j else 0) for i in range(n) for j in range(i, n)))
    ok(f"{tag}: U upper", all(U[i, j] == 0 for i in range(n) for j in range(i)))
    if kind == "nonsingular_pivot":
        ok(f"{tag}: zero pivot needs a swap", bool(d.get("swaps")))
    ok(f"{tag}: det emits", emits(c))
    ci = specs.produce("Q.inverse", A)
    ok(f"{tag}: A B = 1", S * smat(ci["data"]["B"]) == sp.eye(n))
    b = gen.rand_vector(rng, n)
    cs = specs.produce("Q.unique_solve", A, b)
    ok(f"{tag}: A x = b", S * sp.Matrix([q(v) for v in cs["data"]["x"]]) ==
       sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in b]))
    ok(f"{tag}: inverse, solve emit", emits(ci) and emits(cs))
    ok(f"{tag}: Q.singular refused", refused("Q.singular", A))


def main():
    try:
        prop()
    except Exception as e:  # a crash in a producer is a failure, never a pass
        ok(f"property run raised {type(e).__name__}: {str(e)[:300]}", False)
    for f in FAILS[:20]:
        print(f"FAIL {f}")
    print(f"PASS={PASS} FAIL={FAIL}")
    return 0 if FAIL == 0 and PASS > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
