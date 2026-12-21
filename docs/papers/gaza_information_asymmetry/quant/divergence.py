"""Jensen-Shannon divergence between theme-prevalence profiles, with exact partial-identification bounds.

The six themes are multi-label (one post can carry several), so the themes do not form one categorical
distribution. The primary measure is therefore the mean binary JSD over themes:

    D(p, q) = (1/K) * sum_t JS(Bern(p_t), Bern(q_t))      in bits, in [0, 1].

The secondary measure is the JSD between normalised theme profiles, p_t / sum(p), which compares
composition and ignores volume.

Bounds. When each prevalence is known only up to an interval, p_t in [a_t, b_t] and q_t in
[c_t, d_t], the bounds on D follow exactly from three properties of binary JS on the unit square
(the divergence-bounds proposition of the paper, label prop:jsdbounds; Lean: CalChecks/DivergenceBounds.lean):
  * it is convex in each argument separately, so its maximum over a box is attained at one of the
    4 corners (separate convexity is all the corner argument needs);
  * it is nonnegative and vanishes when p = q, so its minimum is 0 when the intervals overlap;
  * for fixed q it is nonincreasing in p below q and nondecreasing above, so for disjoint intervals
    the minimum sits at the facing endpoints.
D is a sum of terms each depending on its own (p_t, q_t), so the bounds on D are the means of the
per-theme bounds. check_divergence.py compares these functions with certified ball arithmetic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _h(x: float) -> float:
    """x log2 x, with 0 log 0 = 0."""
    return 0.0 if x <= 0.0 else x * math.log2(x)


def kl(p: Sequence[float], q: Sequence[float]) -> float:
    """KL divergence in bits; infinite if p puts mass where q has none."""
    s = 0.0
    for a, b in zip(p, q, strict=True):
        if a > 0.0:
            if b <= 0.0:
                return math.inf
            s += a * math.log2(a / b)
    return s


def jsd(p: Sequence[float], q: Sequence[float]) -> float:
    """Jensen-Shannon divergence in bits between two distributions on the same support."""
    m = [(a + b) / 2.0 for a, b in zip(p, q, strict=True)]
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def binary_js(p: float, q: float) -> float:
    """JS(Bern(p), Bern(q)) in bits; requires p, q in [0, 1]."""
    if not (0.0 <= p <= 1.0 and 0.0 <= q <= 1.0):
        raise ValueError("prevalence outside [0, 1]")
    m = (p + q) / 2.0
    hm = -(_h(m) + _h(1.0 - m))
    hp = -(_h(p) + _h(1.0 - p))
    hq = -(_h(q) + _h(1.0 - q))
    return max(0.0, hm - 0.5 * (hp + hq))


def mean_binary_js(p: Sequence[float], q: Sequence[float]) -> float:
    """Primary measure: mean over themes of the binary JSD."""
    return sum(binary_js(a, b) for a, b in zip(p, q, strict=True)) / len(p)


def profile_js(p: Sequence[float], q: Sequence[float]) -> float:
    """Secondary measure: JSD between normalised theme profiles (composition, not volume)."""
    sp, sq = sum(p), sum(q)
    if sp <= 0.0 or sq <= 0.0:
        return math.nan
    return jsd([a / sp for a in p], [b / sq for b in q])


def binary_js_bounds(a: float, b: float, c: float, d: float) -> tuple[float, float]:
    """Exact [inf, sup] of binary JS over p in [a, b], q in [c, d] (subsets of [0, 1])."""
    hi = max(binary_js(x, y) for x in (a, b) for y in (c, d))
    if b < c:
        lo = binary_js(b, c)
    elif d < a:
        lo = binary_js(a, d)
    else:
        lo = 0.0
    return lo, hi


def mean_binary_js_bounds(
    p_box: Sequence[tuple[float, float]], q_box: Sequence[tuple[float, float]]
) -> tuple[float, float]:
    """Exact bounds of the primary measure over a product of per-theme intervals."""
    bs = [binary_js_bounds(a, b, c, d) for (a, b), (c, d) in zip(p_box, q_box, strict=True)]
    k = len(bs)
    return sum(lo for lo, _ in bs) / k, sum(hi for _, hi in bs) / k


def bias_corrected(point: float, draws: Sequence[float]) -> float:
    """Bootstrap bias correction 2*theta_hat - mean(theta*); the plug-in JSD is biased upward."""
    return 2.0 * point - sum(draws) / len(draws)


def metric(d: float) -> float:
    """sqrt(JSD) is a metric on probability distributions (Endres and Schindelin 2003; taken from
    the literature, not formalised here). For the mean binary JSD,
    sqrt(D) = K^{-1/2} * || (sqrt JS_t)_t ||_2, an l2 product of metrics, hence a metric on
    prevalence vectors in [0, 1]^K. Two different corpora can have the same prevalence vector, so
    on corpora it is a pseudometric. Use this, not D, for any triangle-type comparison."""
    return math.sqrt(max(0.0, d))


def correct_joint(obs: Sequence[float], se: Sequence[float], sp: Sequence[float]) -> list[float] | None:
    """Misclassification-correct the distribution over the 2^K theme configurations.

    Assumes classifier errors are conditionally independent across themes given the true
    configuration, so the observation matrix is the Kronecker product of the per-theme matrices
    M_t = [[sp_t, 1 - se_t], [1 - sp_t, se_t]] (columns: true 0/1; rows: observed 0/1). Its inverse
    is the Kronecker product of the inverses, applied axis by axis. Returns None if inadmissible
    (any corrected mass outside [0, 1], or se_t + sp_t <= 1). Bit t of a configuration index is theme t.
    """
    k = len(se)
    if len(obs) != 2 ** k:
        raise ValueError("obs must have 2^K entries")
    v = list(obs)
    for t in range(k):
        det = se[t] + sp[t] - 1.0
        if det <= 0.0:
            return None
        # inverse of [[sp, 1-se], [1-sp, se]] = (1/det) [[se, se-1], [sp-1, sp]]
        i00, i01, i10, i11 = se[t] / det, (se[t] - 1.0) / det, (sp[t] - 1.0) / det, sp[t] / det
        bit = 1 << t
        w = v[:]
        for idx in range(2 ** k):
            if idx & bit:
                continue
            o0, o1 = v[idx], v[idx | bit]
            w[idx] = i00 * o0 + i01 * o1
            w[idx | bit] = i10 * o0 + i11 * o1
        v = w
    if any(x < -1e-12 or x > 1.0 + 1e-12 for x in v):
        return None
    return [min(1.0, max(0.0, x)) for x in v]


def outlier_votes(d_ab: float, d_ac: float, d_bc: float) -> str:
    """Which of three corpora is the odd one out: the one excluded from the closest pair.
    Hypothesis H1 of the paper is d(G,I) < min(d(G,W), d(I,W)), i.e. outlier = W. If two distances
    tie for the smallest, the label earlier in the alphabet is returned; posterior.py, which produces
    the reported votes, counts such ties and finds none."""
    closest = min((d_ab, "c"), (d_ac, "b"), (d_bc, "a"))
    return closest[1]


def em_joint(obs: Sequence[float], se: Sequence[float], sp: Sequence[float],
             iters: int = 500, tol: float = 1e-10) -> tuple[list[float], bool]:
    """Maximum-likelihood correction of the 2^K configuration distribution on the simplex.

    Same observation model as correct_joint (Kronecker product of per-theme matrices, known). EM for a
    mixture with known components: pi <- pi * M^T (o / (M pi)). When the direct inverse is admissible
    it is the MLE and EM converges to it; otherwise EM returns the boundary MLE. The flag reports
    whether the direct inverse was admissible, so a boundary solution is never silent."""
    import numpy as np
    k = len(se)
    o = np.asarray(obs, dtype=float).reshape((2,) * k, order="F")
    mats = [np.array([[sp[t], 1.0 - se[t]], [1.0 - sp[t], se[t]]]) for t in range(k)]

    def apply(x: "np.ndarray", transpose: bool) -> "np.ndarray":
        for t, m in enumerate(mats):
            x = np.moveaxis(np.tensordot(m.T if transpose else m, x, axes=([1], [t])), 0, t)
        return x

    pi = np.full((2,) * k, 1.0 / 2 ** k)
    for _ in range(iters):
        pred = apply(pi, False)
        ratio = np.divide(o, pred, out=np.zeros_like(o), where=pred > 0)
        new = pi * apply(ratio, True)
        new /= new.sum()
        if float(np.abs(new - pi).sum()) < tol:
            pi = new
            break
        pi = new
    direct_ok = correct_joint(obs, se, sp) is not None
    return [float(x) for x in pi.reshape(-1, order="F")], direct_ok
