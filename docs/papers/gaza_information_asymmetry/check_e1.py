"""Independent checks of quant/e1_contrast.py by exact rational arithmetic on small frames and by simulation."""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "quant"))
import e1_contrast as e1  # noqa: E402


def law(x: int, n: int, big_n: int) -> list[Fraction]:
    """Jeffreys Beta-binomial law by the rising-factorial recursion, no floating point."""
    m = big_n - n
    a, b = Fraction(2 * x + 1, 2), Fraction(2 * (n - x) + 1, 2)

    def rise(z: Fraction, k: int) -> Fraction:
        out = Fraction(1)
        for j in range(k):
            out *= z + j
        return out

    out = [Fraction(0)] * (big_n + 1)
    for k in range(m + 1):
        out[x + k] = comb(m, k) * rise(a, k) * rise(b, m - k) / rise(a + b, m)
    return out


def main() -> int:
    ok = bad = 0

    def check(name: str, cond: bool) -> None:
        nonlocal ok, bad
        ok, bad = ok + int(cond), bad + int(not cond)
        if not cond:
            print("FAIL", name)

    for n_i, n_p, n in ((9, 7, 3), (12, 12, 4), (10, 15, 5), (8, 13, 6)):
        for xi in range(n + 1):
            li = law(xi, n, n_i)
            check("law sums to 1", sum(li) == 1)
            check("law", bool(np.allclose([float(v) for v in li], e1.share_pmf(xi, n, n_i), atol=1e-12)))
            for xp in range(n + 1):
                lp = law(xp, n, n_p)
                q = sum((a * b * (Fraction(1) if s * n_p > t * n_i else Fraction(1, 2) if s * n_p == t * n_i else 0)
                         for s, a in enumerate(li) for t, b in enumerate(lp)), Fraction(0))
                check(f"q {n_i} {n_p} {n} {xi} {xp}",
                      abs(float(q) - e1.order_prob(e1.share_pmf(xi, n, n_i), e1.share_pmf(xp, n, n_p))) < 1e-10)
    # the decision table equals the rule evaluated cell by cell
    n_i, n_p, n = 900, 700, 150
    t = e1.decision_table(n, n_i, n_p, 25)
    for a in range(26):
        for b in range(26):
            q1 = e1.order_prob(e1.share_pmf(a, n, n_i), e1.share_pmf(b, n, n_p))
            check("table", int(t[a, b]) == int(q1 >= e1.LEVEL) - int(q1 <= 1 - e1.LEVEL))
    # reading every post recovers the plain posterior; one stratum equals the unstratified law
    check("human, all read", bool(np.allclose(e1.human_pmf(5, [(40, 40, 2), (100, 100, 0)], 150, 900), e1.share_pmf(7, 150, 900))))
    check("one stratum", bool(np.allclose(e1.strata_pmf([(900, 150, 7)], 900), e1.share_pmf(7, 150, 900))))
    check("strata mass", abs(float(e1.strata_pmf([(300, 50, 1), (600, 100, 6)], 900).sum()) - 1) < 1e-10)
    # power against simulated studies
    rng = np.random.default_rng(7)
    t = e1.decision_table(1000, 13000, 11000, 90)
    for si, sp in ((0.030, 0.015), (0.020, 0.020)):
        xi_ = rng.hypergeometric(round(si * 13000), 13000 - round(si * 13000), 1000, 200_000)
        xp_ = rng.hypergeometric(round(sp * 11000), 11000 - round(sp * 11000), 1000, 200_000)
        check("power", abs(float(np.mean(t[xi_, xp_] != 0)) - e1.power(t, 1000, 13000, 11000, si, sp)["reject"]) < 0.006)
    # the recoded counts of Appendix D.10: the estimates follow from the committed counts (check_tables.py checks what is printed)
    here = Path(__file__).resolve().parent
    rec = json.loads((here / "quant/results/rehearsal_e1.json").read_text())
    for name in ("r/Palestine", "r/Israel"):
        r = rec[name]
        est = e1.summary(e1.share_pmf(r["eliminationist"], r["n"], r["N"]))
        check(f"{name} estimate", bool(np.allclose(est, r["estimate"], atol=6e-5)))
    print(f"PASS={ok} FAIL={bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
