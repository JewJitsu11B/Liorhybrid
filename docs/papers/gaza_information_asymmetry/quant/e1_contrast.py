"""Exact two-frame contrast for study E1: posterior ordering probability, interval and power.

Model, for one frame of N eligible posts of which n are a simple random sample and x carry the flag:
Jeffreys prior, so the number of flagged posts among the N - n uncoded ones is Beta-binomial
(N - n, x + 1/2, n - x + 1/2) and the frame share is (x + K) / N, as in posterior.py.

Decision rule: the r/Israel share differs from the r/Palestine share when
q = P(pi_I > pi_P) + P(pi_I = pi_P) / 2 is at least 0.975 or at most 0.025.

The outcome of a study depends on the two counts only, so power is a finite sum over the two
hypergeometric laws. Nothing here is simulated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.stats import betabinom, hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling module, also under python -I
from posterior import diff_quantile  # noqa: E402

F: TypeAlias = NDArray[np.float64]
LEVEL = 0.975


def share_pmf(x: int, n: int, big_n: int, prior: float = 0.5) -> F:
    """Posterior law of the number of flagged posts in the frame, on 0..big_n."""
    out: F = np.zeros(big_n + 1, dtype=np.float64)
    m = big_n - n
    k = np.arange(m + 1)
    out[x:x + m + 1] = betabinom.pmf(k, m, x + prior, n - x + prior)
    return out


def order_prob(pmf_i: F, pmf_p: F) -> float:
    """P(S_I/N_I > S_P/N_P) + P(equal)/2 for independent S_I, S_P. Integer comparisons only."""
    n_i, n_p = len(pmf_i) - 1, len(pmf_p) - 1
    cdf: F = np.concatenate([np.zeros(1), np.cumsum(pmf_p)])
    s: NDArray[np.int64] = np.arange(n_i + 1, dtype=np.int64) * n_p
    below: NDArray[np.int64] = -(-s // n_i)  # count of integers t >= 0 with t * n_i < s
    upto: NDArray[np.int64] = s // n_i + 1  # count of integers t >= 0 with t * n_i <= s
    return float(np.sum(pmf_i * 0.5 * (cdf[below] + cdf[upto])))


def human_pmf(confirmed: int, strata: list[tuple[int, int, int]], n: int, big_n: int) -> F:
    """Posterior law of the frame count from human codes. `confirmed`: model-coded posts the readers confirmed.
    Each stratum is (posts in the sample, posts read, positives found), prior Beta(w, w) with w = size / (2n)."""
    law: F = np.ones(1, dtype=np.float64)
    for size, read, found in strata:
        confirmed += found
        if read < size:
            w, m = size / (2 * n), size - read
            law = np.convolve(law, betabinom.pmf(np.arange(m + 1), m, found + w, read - found + w))
    out: F = np.zeros(big_n + 1, dtype=np.float64)
    for k in np.flatnonzero(law > 1e-12):
        out += law[k] * share_pmf(confirmed + int(k), n, big_n)
    return out


def strata_pmf(strata: list[tuple[int, int, int]], big_n: int) -> F:
    """Post-stratified law. Each stratum is (posts in the frame, posts sampled, positives), prior Beta(W/2, W/2)."""
    law: F = np.ones(1, dtype=np.float64)
    for size, read, x in strata:
        w = size / (2 * big_n)
        part: F = np.zeros(size + 1, dtype=np.float64)
        m = size - read
        part[x:x + m + 1] = betabinom.pmf(np.arange(m + 1), m, x + w, read - x + w) if m else 1.0
        law = np.convolve(law, part)
    return law


def summary(pmf: F) -> tuple[float, float, float]:
    """Posterior mean share and exact equal-tailed 95% limits."""
    n = len(pmf) - 1
    c: F = np.cumsum(pmf)
    return (float(np.arange(n + 1) @ pmf) / n, int(np.searchsorted(c, 0.025)) / n, int(np.searchsorted(c, 0.975)) / n)


def decide(pmf_i: F, pmf_p: F) -> dict[str, float]:
    """q, the decision (+1 r/Israel higher, -1 r/Palestine higher, 0 none) and the exact interval for d."""
    q = order_prob(pmf_i, pmf_p)
    return {"q": q, "decision": float((q >= LEVEL) - (q <= 1 - LEVEL)), "d": summary(pmf_i)[0] - summary(pmf_p)[0],
            "lo": diff_quantile(pmf_i, pmf_p, 0.025), "hi": diff_quantile(pmf_i, pmf_p, 0.975)}


def decision_table(n: int, n_i: int, n_p: int, xmax: int) -> NDArray[np.int8]:
    """+1 where the rule finds I above P, -1 where below, 0 otherwise, for counts 0..xmax."""
    pi = [share_pmf(x, n, n_i) for x in range(xmax + 1)]
    pp = [share_pmf(x, n, n_p) for x in range(xmax + 1)]
    t: NDArray[np.int8] = np.zeros((xmax + 1, xmax + 1), dtype=np.int8)
    for a in range(xmax + 1):
        # order_prob falls as b rises, so only the two crossing points are needed
        b = 0
        while b <= xmax and order_prob(pi[a], pp[b]) >= LEVEL:
            t[a, b] = 1
            b += 1
        b = xmax
        while b >= 0 and order_prob(pi[a], pp[b]) <= 1 - LEVEL:
            t[a, b] = -1
            b -= 1
    return t


def power(t: NDArray[np.int8], n: int, n_i: int, n_p: int, share_i: float, share_p: float) -> dict[str, float]:
    x = np.arange(t.shape[0])
    wi: F = hypergeom.pmf(x, n_i, round(share_i * n_i), n)
    wp: F = hypergeom.pmf(x, n_p, round(share_p * n_p), n)
    up, down = float(wi @ (t == 1) @ wp), float(wi @ (t == -1) @ wp)
    return {"up": up, "down": down, "reject": up + down, "mass": float(wi.sum() * wp.sum())}


SCENARIOS = [(0.035, 0.013), (0.030, 0.015), (0.025, 0.015), (0.020, 0.010), (0.004, 0.004), (0.013, 0.013), (0.025, 0.025), (0.035, 0.035)]


def main() -> int:
    n_i, n_p, n = (int(v) for v in sys.argv[1:4])
    t = decision_table(n, n_i, n_p, 90)
    rows = [{"share_I": a, "share_P": b, "n": n, "N_I": n_i, "N_P": n_p, **power(t, n, n_i, n_p, a, b)}
            for a, b in SCENARIOS]
    ok = all(r["mass"] > 1 - 1e-6 for r in rows) and all(
        r["reject"] <= 0.06 for r in rows if r["share_I"] == r["share_P"])
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps([{k: round(float(v), 4) for k, v in r.items()} for r in rows], indent=0))
    print("PASS" if ok else "FAIL", "(tail mass below 1e-6; false-rejection rate at most 6%)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
