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
from collections.abc import Sequence
from fractions import Fraction as F
from pathlib import Path
from typing import cast

import sympy as sp
from hypothesis import HealthCheck, assume, given, seed, settings, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import emit, gen, schema, specs  # noqa: E402

npass = nfail = 0
FAILS: list[str] = []


def ok(name: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        FAILS.append(name)


def q(s: str) -> sp.Expr:
    v = schema.dec_q(s)
    return sp.Rational(v.numerator, v.denominator)


def smat(M: Sequence[Sequence[str | F]]) -> sp.Matrix:
    return sp.Matrix([[q(x) if isinstance(x, str) else sp.Rational(x.numerator, x.denominator) for x in r]
                      for r in M])


def refused(spec_id: str, *args: object) -> bool:
    try:
        specs.produce(spec_id, *args)
    except (ZeroDivisionError, ValueError):
        return True
    return False


def emits(cert: schema.Cert) -> bool:
    src, name = emit.emit(cert)
    return name.endswith(".result") and "theorem result" in src


# Hypothesis iterates HealthCheck through an unannotated metaclass __iter__ (pyright sees the metaclass);
# the members are checked to be HealthCheck before the cast.
_ALL_HEALTH_CHECKS = list(HealthCheck)
assert all(isinstance(h, HealthCheck) for h in _ALL_HEALTH_CHECKS)
# derandomize=True alone seeds Hypothesis from a digest of prop's source text and signature, so editing
# prop (even adding type annotations) silently changed the examples drawn (PASS=2483 became 2682). The
# seed is pinned to the value that digest gave for the original source, keeping the same 300 examples.
PROP_SEED = int("19590492087340603077162385095405972669086378789300602904250526373422127221600190435647072898234820"
                "462832390553171301")


@seed(PROP_SEED)
@settings(max_examples=300, derandomize=True, deadline=None, database=None,
          suppress_health_check=cast(list[HealthCheck], _ALL_HEALTH_CHECKS))
@given(st.randoms(use_true_random=False), st.integers(1, 6), st.sampled_from(gen.KINDS))
def prop(rng: random.Random, n: int, kind: str) -> None:
    # (n, kind) pairs with no matrix at all (n = 1, nonsingular_pivot) are rejected here, explicitly.
    # Before, rand_matrix searched forever and Hypothesis dropped the example only when its random
    # buffer ran out, silently (all health checks are suppressed above).
    assume(n >= gen.MIN_N[kind])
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


def main() -> int:
    try:
        prop()
    except Exception as e:  # a crash in a producer is a failure, never a pass
        ok(f"property run raised {type(e).__name__}: {str(e)[:300]}", False)
    for f in FAILS[:20]:
        print(f"FAIL {f}")
    print(f"PASS={npass} FAIL={nfail}")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
