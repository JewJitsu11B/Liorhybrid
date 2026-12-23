"""Repeated-sampling behaviour of the estimator in posterior.py.

The posterior statements in posterior.py are statements under a model and a prior. This script
measures what they do under repeated sampling from a known population, with the pilot's design:
two sampling cells per stratum (ordinary, flagged), simple random sampling without replacement in
each, and the frame share as the target.

For every scenario a finite population is built once, with exact theme counts per cell, and then
sampled `reps` times. Because the population is fixed and only the sample varies, the rates below
are design-based: coverage of the frame's true shares, not of a model parameter.

Reported for each scenario and sample size:
  interval coverage   share of replicates whose 95% interval contains the true frame share, per theme
  box coverage        share whose Bonferroni box contains all 2K true shares of a pair of strata
  projection coverage share whose projection interval contains the true D of the pair
  rule rates          share of replicates in which P(share_a > share_b | data) exceeds each threshold,
                      per theme and for any theme (family-wise), under the Jeffreys and uniform priors;
                      with equal true shares this is a false-positive rate, otherwise it is power
  Fisher rates        the same for Fisher's exact test on the ordinary cells
  odd one out         distribution of the largest posterior vote among three strata

Synthetic data only. Usage: python3 -I coverage_posterior.py out.json [reps] [vote_reps] [vote_draws]
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
from divergence import mean_binary_js, mean_binary_js_bounds  # noqa: E402
from posterior import (ALPHA, JEFFREYS, K, NCONF, THEMES, UNIFORM, Cell, count_pmf, d_draws,  # noqa: E402
                       fisher_one_sided, pmf_interval, prob_greater, theme_draws)

SEED = 20261222
THRESHOLDS = {"0.95": 0.95, "0.975": 0.975, "79/80": 79 / 80, "119/120": 119 / 120, "239/240": 239 / 240}
I64 = NDArray[np.int64]

# Prevalence of T1..T6 in the ordinary and the flagged cell. "base" is close to the pilot's pooled
# estimates; "high_t4" raises T4 in the ordinary cell to the pilot's r/Palestine level; "zero" has a
# theme that is absent from the ordinary cell and one that is absent everywhere.
PROFILES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "base": ((0.27, 0.27, 0.02, 0.02, 0.03, 0.05), (0.20, 0.30, 0.30, 0.40, 0.20, 0.10)),
    "high_t4": ((0.27, 0.27, 0.02, 0.14, 0.03, 0.05), (0.20, 0.30, 0.30, 0.40, 0.20, 0.10)),
    "zero": ((0.27, 0.27, 0.00, 0.02, 0.00, 0.05), (0.20, 0.30, 0.10, 0.40, 0.00, 0.10)),
    "outlier": ((0.10, 0.45, 0.10, 0.14, 0.03, 0.05), (0.20, 0.30, 0.30, 0.40, 0.20, 0.10)),
}
CELL_SIZES = (4200, 100)
DESIGNS: dict[str, tuple[int, int]] = {"pilot (30 + 30 per stratum)": (30, 30),
                                        "planned (270 + 30 per stratum)": (270, 30)}
SCENARIOS: dict[str, tuple[str, ...]] = {
    "equal strata": ("base", "base", "base"),
    "T4 higher in the second stratum": ("base", "high_t4", "base"),
    "boundary themes": ("zero", "zero", "zero"),
    "third stratum an outlier": ("base", "base", "outlier"),
}


@dataclass(frozen=True)
class Population:
    """One stratum's frame: for each cell, the configuration index of every post."""

    conf: tuple[I64, ...]

    def true_share(self) -> list[float]:
        tot = sum(len(c) for c in self.conf)
        return [sum(int(((c >> i) & 1).sum()) for c in self.conf) / tot for i in range(K)]


def build(profile: str, rng: np.random.Generator) -> Population:
    """A frame with exactly round(p * N) posts carrying each theme in each cell; themes co-occur at random."""
    cells: list[I64] = []
    for size, prev in zip(CELL_SIZES, PROFILES[profile], strict=True):
        idx = np.zeros(size, dtype=np.int64)
        for i, p in enumerate(prev):
            col = np.zeros(size, dtype=np.int64)
            col[: int(round(p * size))] = 1
            idx += rng.permutation(col) << i
        cells.append(idx)
    return Population(tuple(cells))


def draw(pop: Population, n: tuple[int, int], rng: np.random.Generator) -> list[Cell]:
    out: list[Cell] = []
    for rare, (conf, want) in enumerate(zip(pop.conf, n, strict=True)):
        take = min(want, len(conf))
        got = conf[rng.choice(len(conf), size=take, replace=False)]
        counts = np.bincount(got, minlength=NCONF)
        out.append(Cell(rare, len(conf), take, tuple(int(v) for v in counts), (take, 0, 0, 0)))
    return out


def summarise(cells: list[Cell]) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[Any], list[Any]]:
    """95% intervals, box intervals (as shares), and the Jeffreys and uniform count pmfs, per theme."""
    big = sum(c.N for c in cells)
    n_coded = sum(c.n for c in cells)
    ci: list[tuple[float, float]] = []
    box: list[tuple[float, float]] = []
    pj: list[Any] = []
    pu: list[Any] = []
    for i in range(K):
        xs = [c.positives()[i] for c in cells]
        none_pos, all_pos = sum(xs) == 0, sum(xs) == n_coded
        p = count_pmf(cells, xs, JEFFREYS)
        lo, hi = pmf_interval(p, 1 - ALPHA, none_pos, all_pos)
        ci.append((lo / big, hi / big))
        lo, hi = pmf_interval(p, 1 - ALPHA / (2 * K), none_pos, all_pos)
        box.append((lo / big, hi / big))
        pj.append(p)
        pu.append(count_pmf(cells, xs, UNIFORM))
    return ci, box, pj, pu


def simulate(scenario: str, design: str, reps: int, vote_reps: int, vote_draws: int, seed: list[int]) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    pops = [build(p, rng) for p in SCENARIOS[scenario]]
    truth = [p.true_share() for p in pops]
    n = DESIGNS[design]
    true_d = mean_binary_js(truth[0], truth[1])
    cover = np.zeros(K)
    width = np.zeros(K)
    box_ok = proj_ok = 0
    proj_hi = 0.0
    hits = {prior: {name: np.zeros(K) for name in THRESHOLDS} for prior in ("jeffreys", "uniform")}
    any_hit = {prior: {name: 0 for name in THRESHOLDS} for prior in ("jeffreys", "uniform")}
    either = {name: 0 for name in THRESHOLDS}
    fisher_hit = np.zeros(K)
    fisher_any = fisher_any_bonf = 0
    for _ in range(reps):
        a, b = draw(pops[0], n, rng), draw(pops[1], n, rng)
        ci_a, box_a, pj_a, pu_a = summarise(a)
        ci_b, box_b, pj_b, pu_b = summarise(b)
        for i in range(K):
            cover[i] += ci_a[i][0] - 1e-12 <= truth[0][i] <= ci_a[i][1] + 1e-12
            width[i] += ci_a[i][1] - ci_a[i][0]
        inside = all(box_a[i][0] - 1e-12 <= truth[0][i] <= box_a[i][1] + 1e-12
                     and box_b[i][0] - 1e-12 <= truth[1][i] <= box_b[i][1] + 1e-12 for i in range(K))
        box_ok += inside
        lo, hi = mean_binary_js_bounds(box_a, box_b)
        proj_ok += lo - 1e-12 <= true_d <= hi + 1e-12
        proj_hi += hi
        # the rule is stated for "second stratum above the first"
        pg = {"jeffreys": [prob_greater(pj_b[i], pj_a[i]) for i in range(K)],
              "uniform": [prob_greater(pu_b[i], pu_a[i]) for i in range(K)]}
        pl = [prob_greater(pj_a[i], pj_b[i]) for i in range(K)]
        for prior, vals in pg.items():
            for name, thr in THRESHOLDS.items():
                flags = np.array([v > thr for v in vals])
                hits[prior][name] += flags
                any_hit[prior][name] += bool(flags.any())
        for name, thr in THRESHOLDS.items():
            either[name] += any(max(u, v) > thr for u, v in zip(pg["jeffreys"], pl, strict=True))
        pf = [float(fisher_one_sided(b[0].positives()[i], b[0].n, a[0].positives()[i], a[0].n)) for i in range(K)]
        fisher_hit += np.array([v < 0.05 for v in pf])
        fisher_any += any(v < 0.05 for v in pf)
        fisher_any_bonf += any(v < 0.05 / K for v in pf)
    out: dict[str, Any] = {
        "scenario": scenario, "design": design, "replicates": reps, "profiles": list(SCENARIOS[scenario]),
        "true_share_first": [round(v, 5) for v in truth[0]], "true_share_second": [round(v, 5) for v in truth[1]],
        "true_D_first_second": round(true_d, 6),
        "interval_coverage": dict(zip(THEMES, [round(float(v) / reps, 4) for v in cover], strict=True)),
        "interval_mean_width": dict(zip(THEMES, [round(float(v) / reps, 4) for v in width], strict=True)),
        "box_coverage": round(box_ok / reps, 4), "projection_coverage": round(proj_ok / reps, 4),
        "projection_mean_upper_D": round(proj_hi / reps, 5),
        "rule_rate_second_above_first": {
            prior: {name: {"per_theme": dict(zip(THEMES, [round(float(v) / reps, 4) for v in hits[prior][name]], strict=True)),
                           "any_theme": round(any_hit[prior][name] / reps, 4)} for name in THRESHOLDS}
            for prior in hits},
        "rule_rate_either_direction_any_theme": {name: round(v / reps, 4) for name, v in either.items()},
        "fisher_ordinary_cells": {"per_theme_p_below_0.05": dict(zip(THEMES, [round(float(v) / reps, 4) for v in fisher_hit], strict=True)),
                                  "any_theme_p_below_0.05": round(fisher_any / reps, 4),
                                  "any_theme_p_below_0.05_over_K": round(fisher_any_bonf / reps, 4)}}
    # odd one out among the three strata
    top: list[float] = []
    winner = np.zeros(3)
    for _ in range(vote_reps):
        dr = [theme_draws(draw(p, n, rng), vote_draws, rng) for p in pops]
        dab, dac, dbc = d_draws(dr[0], dr[1]), d_draws(dr[0], dr[2]), d_draws(dr[1], dr[2])
        closest = np.argmin(np.stack([dab, dac, dbc]), axis=0)      # 0: third is odd; 1: second; 2: first
        votes = [float((closest == 2).mean()), float((closest == 1).mean()), float((closest == 0).mean())]
        top.append(max(votes))
        winner[int(np.argmax(votes))] += 1
    tq = np.quantile(np.array(top), [0.05, 0.25, 0.5, 0.75, 0.95])
    out["odd_one_out"] = {
        "replicates": vote_reps, "draws_per_replicate": vote_draws,
        "true_D": {"first_second": round(true_d, 6), "first_third": round(mean_binary_js(truth[0], truth[2]), 6),
                   "second_third": round(mean_binary_js(truth[1], truth[2]), 6)},
        "largest_vote_quantiles": dict(zip(("q05", "q25", "q50", "q75", "q95"), [round(float(v), 3) for v in tq], strict=True)),
        "share_largest_vote_at_least": {str(c): round(float(np.mean(np.array(top) >= c)), 4) for c in (0.5, 0.6, 0.8, 0.9, 0.95)},
        "share_named_odd": dict(zip(("first", "second", "third"), [round(float(v) / vote_reps, 4) for v in winner], strict=True))}
    return out


def main(out_path: str, reps: int = 2000, vote_reps: int = 400, vote_draws: int = 4000) -> None:
    runs: list[dict[str, Any]] = []
    for si, scenario in enumerate(SCENARIOS):
        for di, design in enumerate(DESIGNS):
            runs.append(simulate(scenario, design, reps, vote_reps, vote_draws, [SEED, si, di]))
            r = runs[-1]
            print(f"{scenario} | {design}: interval cov {min(r['interval_coverage'].values()):.3f}-"
                  f"{max(r['interval_coverage'].values()):.3f}, box {r['box_coverage']:.3f}, projection "
                  f"{r['projection_coverage']:.3f}, any-theme rule 119/120 (Jeffreys) "
                  f"{r['rule_rate_second_above_first']['jeffreys']['119/120']['any_theme']:.3f}", flush=True)
    res = {"note": "synthetic populations; design-based repeated sampling; see the module docstring",
           "seed": SEED, "cell_sizes": list(CELL_SIZES), "profiles": {k: [list(v[0]), list(v[1])] for k, v in PROFILES.items()},
           "themes": list(THEMES), "alpha": ALPHA, "thresholds": THRESHOLDS, "runs": runs}
    Path(out_path).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], *(int(v) for v in sys.argv[2:5]))
