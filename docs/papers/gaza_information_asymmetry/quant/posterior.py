"""Classifier-free inference from the gold-coded two-phase sample.

Design (pipeline.sample_stage). In each stratum the filtered frame is split into two sampling cells:
cell 1 holds the posts the classifier flagged for a rare theme (T3-T5), cell 0 the rest. Cell k has
N_k posts; n_k of them were drawn by simple random sampling without replacement and coded. The gold
file stores weight = N_k / n_k, so N_k = weight * n_k.

Target. The share of posts in the stratum's filtered frame that carry theme t, a finite-population
quantity: pi_t = S_t / N, with S_t the number of theme-t posts in the frame and N the frame size.

Model. Every post has one of the 2^K theme configurations. Within a cell the posts are exchangeable:
given the cell's configuration shares theta they are independent draws from theta, and theta has a
Dirichlet prior with total mass `prior_mass` spread evenly over the 2^K configurations. With total
mass 1 every theme's marginal prior is Beta(1/2, 1/2), the Jeffreys prior; with total mass 2 it is
uniform. Given the n_k coded posts, theta is Dirichlet(counts + prior_mass / 2^K), and the
configuration counts of the N_k - n_k posts that were not coded are Multinomial(N_k - n_k, theta):
the Dirichlet-multinomial posterior predictive. For one theme with x coded positives, the number of
positives among the uncoded posts is therefore Beta-binomial(N_k - n_k, x + c, n_k - x + c) with
c = prior_mass / 2. Cells are independent and so are strata. A cell coded in full (n_k = N_k)
contributes its observed counts with no posterior uncertainty.

What is exact and what is simulated. Everything about one theme at a time is computed from the
exact posterior law of S_t, a convolution of Beta-binomial laws: means, intervals, the box used for
the projection interval, and the probability that one stratum's prevalence exceeds another's. No
Monte Carlo error enters those numbers (floating-point error is of order 1e-12, and
check_posterior.py re-derives the headline ones in certified ball arithmetic). Functionals of
several themes at once (the divergence D per draw and the odd-one-out vote) use joint draws from
the Dirichlet-multinomial law, which keeps the co-occurrence of themes within posts.

Intervals. Equal-tailed: lower limit min{s : P(S <= s) >= a/2}, upper limit
min{s : P(S <= s) >= 1 - a/2}, so the posterior probability of the interval is at least 1 - a.
When a theme has no coded positive anywhere in a stratum the lower limit is set to 0, and when
every coded post is positive the upper limit is set to 1, so a boundary value is never excluded.

What is assumed. The coded posts of a cell are a simple random sample of it, so the order in which
a cell's posts would be drawn is exchangeable by design, whatever threads, days or authors the posts
share. The only modelling choice is the prior on the cell's composition. Nothing is assumed about
independence between posts as they were written.

Limits. The posterior conditions on the frame: its channels, its period and its inclusion rules. It
says nothing about how well the frame represents a population, and coder error is not modelled.
Posterior probabilities are statements under this model and prior; coverage_posterior.py measures
how the intervals and decision rules behave under repeated sampling.

A second reading, for sensitivity only. If the frame is itself regarded as a sample from an
unbounded process whose cell prevalences are theta_k, the quantity compared between strata becomes
sum_k (N_k / N) theta_k with theta_k ~ Beta(x_k + c, n_k - x_k + c). That reading does assume
independent posts, which threads and news days violate, so it is reported beside the frame result
and never in place of it. Its probabilities are bracketed by `process_prob_bounds`: each term
w_k theta_k is rounded down, and up, to a lattice of spacing 1 / LATTICE, which gives a lower and an
upper bound on P(pi_a > pi_b) that differ by the probability of a near-tie.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal, special

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling module, also under python -I
from divergence import mean_binary_js, mean_binary_js_bounds  # noqa: E402

THEMES = ("T1", "T2", "T3", "T4", "T5", "T6")
STANCES = ("pal", "isr", "both", "neither")
K = len(THEMES)
NCONF = 2 ** K
BITS: NDArray[np.float64] = np.array([[(j >> i) & 1 for i in range(K)] for j in range(NCONF)], dtype=np.float64)
SEED = 20261221
ALPHA = 0.05
M_DEFAULT = 200_000
CHUNK = 50_000
JEFFREYS = 0.5
UNIFORM = 1.0
LATTICE = 400_000
F64 = NDArray[np.float64]


@dataclass(frozen=True)
class Cell:
    """One sampling cell: N posts, n coded, counts of the 2^K theme configurations and of stances."""

    rare: int
    N: int
    n: int
    conf: tuple[int, ...]
    stance: tuple[int, ...]

    def positives(self) -> tuple[int, ...]:
        """Coded posts carrying each theme (length K)."""
        return tuple(sum(c for j, c in enumerate(self.conf) if (j >> i) & 1) for i in range(K))

    def to_json(self) -> dict[str, Any]:
        return {"rare": self.rare, "N": self.N, "n": self.n,
                "positives": dict(zip(THEMES, self.positives(), strict=True)),
                "configurations": {"".join(str((j >> i) & 1) for i in range(K)): c
                                   for j, c in enumerate(self.conf) if c},
                "stance": dict(zip(STANCES, self.stance, strict=True))}

    @staticmethod
    def from_json(d: dict[str, Any]) -> Cell:
        conf = [0] * NCONF
        for bits, c in d["configurations"].items():
            conf[sum(int(b) << i for i, b in enumerate(bits))] = int(c)
        cell = Cell(int(d["rare"]), int(d["N"]), int(d["n"]), tuple(conf), tuple(int(d["stance"][s]) for s in STANCES))
        if sum(cell.conf) != cell.n or sum(cell.stance) != cell.n or not 0 < cell.n <= cell.N:
            raise ValueError("cell counts are inconsistent")
        return cell


def load_cells(path: str) -> dict[str, list[Cell]]:
    """Sampling cells per stratum. Reads either the gold file (JSONL; fields stratum, rare_cell,
    weight, T1..T6, stance) or a JSON file of sufficient statistics written by `cells_json`."""
    text = Path(path).read_text()
    if path.endswith(".json"):
        return {s: [Cell.from_json(c) for c in cs] for s, cs in sorted(json.loads(text)["strata"].items())}
    raw: dict[tuple[str, int], dict[str, Any]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        c = raw.setdefault((g["stratum"], int(g["rare_cell"])),
                           {"n": 0, "w": set(), "conf": [0] * NCONF, "stance": [0] * len(STANCES)})
        c["n"] += 1
        c["w"].add(float(g["weight"]))
        c["conf"][sum(int(g[t]) << i for i, t in enumerate(THEMES))] += 1
        c["stance"][STANCES.index(g["stance"])] += 1
    out: dict[str, list[Cell]] = {}
    for (s, rare), c in sorted(raw.items()):
        if len(c["w"]) != 1:
            raise ValueError(f"cell {s}/{rare}: weights differ within a sampling cell")
        big = next(iter(c["w"])) * c["n"]
        if abs(big - round(big)) > 1e-6 or round(big) < c["n"]:
            raise ValueError(f"cell {s}/{rare}: weight * n = {big} is not a cell size")
        out.setdefault(s, []).append(Cell(rare, int(round(big)), c["n"], tuple(c["conf"]), tuple(c["stance"])))
    return out


def cells_json(cells: dict[str, list[Cell]]) -> dict[str, Any]:
    """Sufficient statistics of the coded sample: per cell N, n, configuration counts, stance counts.
    The whole analysis depends on the coded sample only through these. No text, no identifiers."""
    return {"themes": list(THEMES), "configuration_key": "one character per theme in the order of `themes`",
            "strata": {s: [c.to_json() for c in cs] for s, cs in sorted(cells.items())}}


# ---------------------------------------------------------------------------------------------
# Exact single-theme posterior
# ---------------------------------------------------------------------------------------------

def betabinom_pmf(n: int, a: float, b: float) -> F64:
    """pmf of Beta-binomial(n, a, b) on 0..n. Built from pmf(0) = B(a, n + b) / B(a, b) and the
    ratio pmf(j + 1) / pmf(j) = (n - j)(a + j) / ((j + 1)(b + n - j - 1)), in logs."""
    if n == 0:
        return np.ones(1)
    j = np.arange(n, dtype=np.float64)
    step = np.log(n - j) + np.log(a + j) - np.log(j + 1.0) - np.log(b + n - j - 1.0)
    log0 = math.lgamma(n + b) - math.lgamma(b) - math.lgamma(n + a + b) + math.lgamma(a + b)
    p: F64 = np.exp(log0 + np.concatenate(([0.0], np.cumsum(step))))
    total = float(p.sum())
    if abs(total - 1.0) > 1e-9:
        raise ArithmeticError(f"Beta-binomial pmf sums to {total}")
    return p / total


def count_pmf(cells: list[Cell], coded: list[int], c: float = JEFFREYS) -> F64:
    """Exact posterior pmf of the number of positives in the whole stratum frame (support 0..N),
    for a binary attribute with coded[k] positives among the n_k coded posts of cells[k]."""
    out: F64 = np.ones(1)
    for cell, x in zip(cells, coded, strict=True):
        part = np.zeros(cell.N + 1)
        part[x:x + cell.N - cell.n + 1] = betabinom_pmf(cell.N - cell.n, x + c, cell.n - x + c)
        out = np.convolve(out, part)
    return out


def exact_mean(cells: list[Cell], coded: list[int], c: float = JEFFREYS) -> Fraction:
    """Posterior mean of the frame share, in closed form:
    sum_k [x_k + (N_k - n_k)(x_k + c) / (n_k + 2c)] / N."""
    cc = Fraction(c).limit_denominator(4)
    tot = sum(cell.N for cell in cells)
    return sum((Fraction(x) + Fraction(cell.N - cell.n) * (x + cc) / (cell.n + 2 * cc)
                for cell, x in zip(cells, coded, strict=True)), Fraction(0)) / tot


def pmf_interval(p: F64, level: float, none_positive: bool, all_positive: bool) -> tuple[int, int]:
    """Equal-tailed interval for the count S from its pmf, as counts (s_lo, s_hi); the posterior
    probability of s_lo <= S <= s_hi is at least `level`. Divide by N = len(p) - 1 for shares."""
    big = len(p) - 1
    cdf = np.cumsum(p)
    a = (1.0 - level) / 2.0
    lo = int(np.searchsorted(cdf, a, side="left"))
    hi = min(big, int(np.searchsorted(cdf, 1.0 - a, side="left")))
    return (0 if none_positive else lo, big if all_positive else hi)


def outward(lo: float, hi: float, digits: int) -> list[float]:
    """Round an interval outward, so the rounded interval contains the exact one."""
    q = 10.0 ** digits
    return [math.floor(lo * q + 1e-9) / q, math.ceil(hi * q - 1e-9) / q]


def prob_greater(pa: F64, pb: F64) -> float:
    """P(S_a / N_a > S_b / N_b) for independent counts with pmfs pa (on 0..N_a) and pb (on 0..N_b)."""
    na, nb = len(pa) - 1, len(pb) - 1
    cdf_b = np.cumsum(pb)
    sa = np.arange(na + 1, dtype=np.int64)
    top = (sa * nb - 1) // na          # largest s_b with s_b * N_a < s_a * N_b; -1 when s_a = 0
    below = np.where(top >= 0, cdf_b[np.clip(top, 0, nb)], 0.0)
    return float(np.dot(pa, below))


def diff_cdf(pa: F64, pb: F64, d: float) -> float:
    """P(S_a / N_a - S_b / N_b <= d)."""
    na, nb = len(pa) - 1, len(pb) - 1
    cdf_a = np.cumsum(pa)
    sb = np.arange(nb + 1, dtype=np.float64)
    top = np.floor(na * (d + sb / nb) + 1e-9).astype(np.int64)
    part = np.where(top >= 0, cdf_a[np.clip(top, 0, na)], 0.0)
    return float(np.dot(pb, part))


def diff_quantile(pa: F64, pb: F64, q: float) -> float:
    """Smallest d (to 1e-6) with P(S_a / N_a - S_b / N_b <= d) >= q, by bisection on the exact CDF."""
    lo, hi = -1.0, 1.0
    while hi - lo > 1e-6:
        mid = (lo + hi) / 2.0
        if diff_cdf(pa, pb, mid) >= q:
            hi = mid
        else:
            lo = mid
    return hi


def ht(cells: list[Cell], coded: list[int]) -> Fraction:
    """Design-weighted (Horvitz-Thompson) share: sum_k N_k * x_k / n_k over sum_k N_k."""
    return sum((Fraction(cell.N * x, cell.n) for cell, x in zip(cells, coded, strict=True)),
               Fraction(0)) / sum(cell.N for cell in cells)


def lattice_pmf(cells: list[Cell], coded: list[int], c: float = JEFFREYS, lattice: int = LATTICE) -> F64:
    """pmf of L = sum_k floor(w_k theta_k * lattice) for independent theta_k ~ Beta(x_k + c, n_k - x_k + c)
    and w_k = N_k / N. With m = len(cells): L / lattice <= sum_k w_k theta_k <= (L + m) / lattice."""
    tot = sum(cell.N for cell in cells)
    out: F64 = np.ones(1)
    for cell, x in zip(cells, coded, strict=True):
        w = cell.N / tot
        bins = int(math.ceil(w * lattice - 1e-12))
        edges = np.minimum(1.0, np.arange(bins + 1) / (w * lattice))
        cdf = np.asarray(special.betainc(x + c, cell.n - x + c, edges), dtype=np.float64)
        cdf[-1] = 1.0
        part = np.diff(cdf)
        out = np.asarray(signal.fftconvolve(out, part), dtype=np.float64) if len(out) > 1 else part
    return np.clip(out, 0.0, None)


def process_prob_bounds(la: F64, ma: int, lb: F64, mb: int) -> tuple[float, float]:
    """Bounds on P(pi_a > pi_b) from the lattice pmfs of two strata with ma and mb cells:
    P(L_a > L_b + mb) <= P(pi_a > pi_b) <= P(L_a + ma > L_b)."""
    n = max(len(la), len(lb)) + ma + mb + 2
    a: F64 = np.zeros(n)
    b: F64 = np.zeros(n)
    a[:len(la)], b[:len(lb)] = la, lb
    cdf_b = np.cumsum(b)
    idx = np.arange(n)
    lo_top, hi_top = idx - mb - 1, idx + ma - 1
    lo = float(np.dot(a, np.where(lo_top >= 0, cdf_b[np.clip(lo_top, 0, n - 1)], 0.0)))
    hi = float(np.dot(a, np.where(hi_top >= 0, cdf_b[np.clip(hi_top, 0, n - 1)], 0.0)))
    return lo, min(1.0, hi)


def fisher_one_sided(xa: int, na: int, xb: int, nb: int) -> Fraction:
    """Exact one-sided Fisher p-value for 'rate a > rate b': P(X >= xa) under the hypergeometric law
    with margins fixed. Exact rational arithmetic."""
    tot_pos = xa + xb
    den = math.comb(na + nb, tot_pos)
    return Fraction(sum(math.comb(na, i) * math.comb(nb, tot_pos - i)
                        for i in range(xa, min(na, tot_pos) + 1) if tot_pos - i <= nb), den)


# ---------------------------------------------------------------------------------------------
# Joint draws for functionals of several themes
# ---------------------------------------------------------------------------------------------

def theme_draws(cells: list[Cell], m: int, rng: np.random.Generator, prior_mass: float = 1.0) -> F64:
    """m joint posterior draws of the K finite-population theme prevalences of one stratum (rows: draws)."""
    tot = sum(c.N for c in cells)
    out: F64 = np.zeros((m, K))
    for c in cells:
        x = np.asarray(c.positives(), dtype=np.float64)
        if c.n == c.N:
            out += x / tot
            continue
        alpha = np.asarray(c.conf, dtype=np.float64) + prior_mass / NCONF
        for lo in range(0, m, CHUNK):
            hi = min(m, lo + CHUNK)
            theta = rng.dirichlet(alpha, size=hi - lo)
            theta /= theta.sum(axis=1, keepdims=True)
            uncoded = rng.multinomial(c.N - c.n, theta).astype(np.float64)
            out[lo:hi] += (x + uncoded @ BITS) / tot
    return out


def binary_js_vec(p: F64, q: F64) -> F64:
    """Elementwise JS(Bern(p), Bern(q)) in bits."""
    def h(x: F64) -> F64:
        x = np.clip(x, 0.0, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r: F64 = -(np.where(x > 0, x * np.log2(x), 0.0) + np.where(x < 1, (1 - x) * np.log2(1 - x), 0.0))
        return r
    out: F64 = np.maximum(0.0, h((p + q) / 2.0) - 0.5 * (h(p) + h(q)))
    return out


def d_draws(a: F64, b: F64) -> F64:
    """Mean binary JSD per draw for two (m, K) arrays of prevalences."""
    out: F64 = binary_js_vec(a, b).mean(axis=1)
    return out


# ---------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------

def stratum_summary(cs: list[Cell]) -> tuple[dict[str, Any], dict[str, F64], dict[str, F64]]:
    """Exact single-theme results for one stratum, plus the Jeffreys and uniform-prior count pmfs."""
    n_coded = sum(c.n for c in cs)
    big = sum(c.N for c in cs)
    lvl_box = 1.0 - ALPHA / (2 * K)
    pmf_j: dict[str, F64] = {}
    pmf_u: dict[str, F64] = {}
    prev: dict[str, Any] = {}
    for i, t in enumerate(THEMES):
        xs = [c.positives()[i] for c in cs]
        none_pos, all_pos = sum(xs) == 0, sum(xs) == n_coded
        pmf_j[t] = count_pmf(cs, xs, JEFFREYS)
        pmf_u[t] = count_pmf(cs, xs, UNIFORM)
        ci = pmf_interval(pmf_j[t], 1 - ALPHA, none_pos, all_pos)
        prev[t] = {"mean": round(float(exact_mean(cs, xs)), 5),
                   "ci95": [round(v / big, 5) for v in ci], "ci95_counts": list(ci),
                   "box_counts": list(pmf_interval(pmf_j[t], lvl_box, none_pos, all_pos)),
                   "design_weighted": round(float(ht(cs, xs)), 5), "coded_positives": int(sum(xs))}
    stance: dict[str, Any] = {}
    for j, name in enumerate(STANCES):
        cnt = [c.stance[j] for c in cs]
        p = count_pmf(cs, cnt, JEFFREYS)
        stance[name] = {"mean": round(float(exact_mean(cs, cnt)), 5),
                        "ci95": [round(v / big, 5)
                                 for v in pmf_interval(p, 1 - ALPHA, sum(cnt) == 0, sum(cnt) == n_coded)],
                        "design_weighted": round(float(ht(cs, cnt)), 5), "coded": int(sum(cnt))}
    w = [c.N / c.n for c in cs for _ in range(c.n)]
    summary = {"n_coded": n_coded, "frame_size": big,
               "n_eff_kish": round(sum(w) ** 2 / sum(v * v for v in w), 1),
               "cells": [c.to_json() for c in cs], "prevalence": prev, "stance": stance}
    return summary, pmf_j, pmf_u


def analyse(cells: dict[str, list[Cell]], m: int = M_DEFAULT, seed: int = SEED,
            contrasts: bool = True) -> dict[str, Any]:
    keys = sorted(cells)
    lvl_box = 1.0 - ALPHA / (2 * K)
    res: dict[str, Any] = {
        "method": {"model": "Dirichlet-multinomial per sampling cell; Dirichlet prior of total mass 1 spread evenly "
                            "over the 2^K theme configurations (Jeffreys Beta(1/2,1/2) marginal for each theme); "
                            "finite-population target",
                   "single_theme": "exact posterior law of the frame count (convolution of Beta-binomial laws)",
                   "joint": "Dirichlet-multinomial draws per stratum", "draws": m, "seed": seed,
                   "alpha": ALPHA, "box_level_per_coordinate": lvl_box, "themes": list(THEMES),
                   "process_reading": "bounds from rounding each cell's weighted prevalence down and up to a "
                                      "lattice; Beta(x + 1/2, n - x + 1/2) per cell", "lattice": LATTICE},
        "strata": {}, "contrasts": {}, "pairs": {}, "triples": {}, "triple_ties": {}}
    pmf_j: dict[str, dict[str, F64]] = {}
    pmf_u: dict[str, dict[str, F64]] = {}
    draws: dict[str, F64] = {}
    for si, s in enumerate(keys):
        res["strata"][s], pmf_j[s], pmf_u[s] = stratum_summary(cells[s])
        draws[s] = theme_draws(cells[s], m, np.random.default_rng([seed, si]))
    if contrasts:
        lat = {s: [lattice_pmf(cells[s], [c.positives()[i] for c in cells[s]]) for i in range(K)] for s in keys}
        for a, b in itertools.permutations(keys, 2):
            per: dict[str, Any] = {}
            ia = max(range(len(cells[a])), key=lambda k: cells[a][k].N)
            ib = max(range(len(cells[b])), key=lambda k: cells[b][k].N)
            ca, cb = cells[a][ia], cells[b][ib]
            for i, t in enumerate(THEMES):
                pa, pb = pmf_j[a][t], pmf_j[b][t]
                xa, xb = ca.positives()[i], cb.positives()[i]
                f = fisher_one_sided(xa, ca.n, xb, cb.n)
                plo, phi = process_prob_bounds(lat[a][i], len(cells[a]), lat[b][i], len(cells[b]))
                # the same probability after one code in the largest cell is changed against the contrast
                xs_a = [c.positives()[i] for c in cells[a]]
                xs_b = [c.positives()[i] for c in cells[b]]
                fewer = more = None
                if xa > 0:
                    xs = list(xs_a)
                    xs[ia] -= 1
                    fewer = round(prob_greater(count_pmf(cells[a], xs), pb), 6)
                if xb < cb.n:
                    xs = list(xs_b)
                    xs[ib] += 1
                    more = round(prob_greater(pa, count_pmf(cells[b], xs)), 6)
                per[t] = {"diff_mean": round(res["strata"][a]["prevalence"][t]["mean"]
                                             - res["strata"][b]["prevalence"][t]["mean"], 5),
                          "diff_ci95": [round(diff_quantile(pa, pb, q), 5) for q in (0.025, 0.975)],
                          "p_gt0": round(prob_greater(pa, pb), 6), "p_lt0": round(prob_greater(pb, pa), 6),
                          "p_gt0_uniform_prior": round(prob_greater(pmf_u[a][t], pmf_u[b][t]), 6),
                          "p_gt0_process_reading_bounds": [math.floor(plo * 1e6) / 1e6, math.ceil(phi * 1e6) / 1e6],
                          "p_gt0_if_one_positive_fewer_in_a": fewer,
                          "p_gt0_if_one_positive_more_in_b": more,
                          "largest_cells": {"a": [xa, ca.n], "b": [xb, cb.n],
                                            "weight_share": [round(ca.N / sum(c.N for c in cells[a]), 4),
                                                             round(cb.N / sum(c.N for c in cells[b]), 4)],
                                            "fisher_one_sided_p": round(float(f), 6),
                                            "fisher_exact": f"{f.numerator}/{f.denominator}"}}
            res["contrasts"][f"{a} minus {b}"] = per
    boxes = {s: [(res["strata"][s]["prevalence"][t]["box_counts"][0] / res["strata"][s]["frame_size"],
                  res["strata"][s]["prevalence"][t]["box_counts"][1] / res["strata"][s]["frame_size"])
                 for t in THEMES] for s in keys}
    means = {s: [res["strata"][s]["prevalence"][t]["mean"] for t in THEMES] for s in keys}
    hts = {s: [res["strata"][s]["prevalence"][t]["design_weighted"] for t in THEMES] for s in keys}
    dd: dict[tuple[str, str], F64] = {}
    for a, b in itertools.combinations(keys, 2):
        d = d_draws(draws[a], draws[b])
        dd[(a, b)] = d
        lo, hi = mean_binary_js_bounds(boxes[a], boxes[b])
        d_mean = mean_binary_js(means[a], means[b])
        d_ht = mean_binary_js(hts[a], hts[b])
        inside = np.ones(m, dtype=bool)
        for s in (a, b):
            for i in range(K):
                inside &= (draws[s][:, i] >= boxes[s][i][0] - 1e-12) & (draws[s][:, i] <= boxes[s][i][1] + 1e-12)
        res["pairs"][f"{a} vs {b}"] = {
            "D_at_design_weighted": round(d_ht, 5), "sqrtD_at_design_weighted": round(math.sqrt(d_ht), 4),
            "D_at_posterior_means": round(d_mean, 5), "sqrtD_at_posterior_means": round(math.sqrt(d_mean), 4),
            "D_posterior_mean": round(float(d.mean()), 5), "D_posterior_median": round(float(np.median(d)), 5),
            "D_posterior_ci95_biased_away_from_0": [round(float(v), 5) for v in np.quantile(d, [0.025, 0.975])],
            "D_projection_interval": outward(lo, hi, 5),
            "sqrtD_projection_interval": outward(math.sqrt(lo), math.sqrt(hi), 4),
            "box_joint_posterior_probability": round(float(inside.mean()), 4),
            "projection_interval_posterior_probability": round(float(((d >= lo - 1e-12) & (d <= hi + 1e-12)).mean()), 4)}
    for a, b, c in itertools.combinations(keys, 3):
        dab, dac, dbc = dd[(a, b)], dd[(a, c)], dd[(b, c)]
        closest = np.argmin(np.stack([dab, dac, dbc]), axis=0)   # 0: a-b closest, so c is odd; 1: b odd; 2: a odd
        res["triples"][" / ".join((a, b, c))] = {
            c: round(float((closest == 0).mean()), 4), b: round(float((closest == 1).mean()), 4),
            a: round(float((closest == 2).mean()), 4)}
        # argmin takes the first of equal values; the number of draws with a tie for the smallest D is recorded
        low = np.minimum(np.minimum(dab, dac), dbc)
        res["triple_ties"][" / ".join((a, b, c))] = int(
            ((dab == low).astype(np.int64) + (dac == low).astype(np.int64) + (dbc == low).astype(np.int64) > 1).sum())
    return res


def run(gold_path: str, out_path: str, m: int = M_DEFAULT, seed: int = SEED) -> dict[str, Any]:
    cells = load_cells(gold_path)
    res = analyse(cells, m, seed)
    Path(out_path).write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "cells":
        Path(sys.argv[3]).write_text(json.dumps(cells_json(load_cells(sys.argv[2])), indent=1) + "\n")
        print("wrote", sys.argv[3])
    else:
        r = run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else M_DEFAULT)
        print(json.dumps({s: {t: [v["prevalence"][t]["mean"], *v["prevalence"][t]["ci95"]] for t in THEMES}
                          for s, v in r["strata"].items()}, indent=1))
