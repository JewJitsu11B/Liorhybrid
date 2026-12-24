"""Build python/faults/conditions.toml: the conditions each registry spec checks, declared by name, and the
conditions every planted fault breaks (format: v0.1.9 step 0, s0_conditions_format.md; reader:
tools/fault_conditions.py).

    python tools/build_conditions.py           # rewrite python/faults/conditions.toml
    python tools/build_conditions.py --check   # exit 1 when the committed file differs from a fresh build

Declarations and hand tags are data in this file. Tags of the F0, F1 linear-program and F1-marg faults are computed
by tools/condition_eval.py from the fault certificates, the G5 value corruptions of python/examples and the
PLANTED faults of python/check_marginal.py. Typed from the s0b scratch builder (v0.1.9 step 0, D5).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]          # custodes/
for _p in (ROOT.parent, ROOT, ROOT / "tools", ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tool itself runs on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise SystemExit("build_conditions.py needs Python 3.11+ (tomllib)")

from tools.condition_eval import SPECS as EVAL_SPECS  # noqa: E402
from tools.condition_eval import broken  # noqa: E402

OUT = ROOT / "python" / "faults" / "conditions.toml"
M, FM = "math", "form"
EXACT = ("form.exact_rationals", FM, "every number is a canonical rational string p/q (no floats, no 2/4)")
Cond = tuple[str, str, str, list[str]]
Tag = tuple[str, str, str, list[str]]


def c(name: str, kind: str, stmt: str, implied: list[str] | None = None) -> Cond:
    return (name, kind, stmt, implied or [])


DECL = {
    "Q.unique_solve": [c("solves", M, "A x = b"), c("left_inverse", M, "B A = 1, so A has full column rank and x is the only solution"), c("form.shapes", FM, "every matrix and vector has the size the spec requires"), c(*EXACT)],
    "Q.inverse": [c("product_identity", M, "A B = 1 (B A = 1 and A^-1 = B follow for square matrices over a field)"),
                  c("form.shapes", FM, "every matrix and vector has the size the spec requires"), c(*EXACT)],
    "Q.det": [c("l_unit_lower", M, "L is unit lower triangular"), c("u_upper", M, "U is upper triangular"),
              c("lu_product", M, "L U = P A, P the row permutation of the listed swaps (the integer route: M A = U, M = L^-1)"),
              c("d_diag_product", M, "d = (-1)^(number of swaps) prod U_ii"),
              c("form.swaps", FM, "swaps, when present, is a nonempty list of [i, j] with 0 <= i < j < n"), c("form.shapes", FM, "every matrix and vector has the size the spec requires"), c(*EXACT)],
    "Q.posdef": [c("ldl_product", M, "A = L diag(dv) L^T"), c("l_unit_lower", M, "L is unit lower triangular"),
                 c("pivots_positive", M, "every dv_i > 0"), c("form.shapes", FM, "every matrix and vector has the size the spec requires"), c(*EXACT)],
    "QI.posdef": [c("ldl_product", M, "A = L diag(dv) L^H"), c("l_unit_lower", M, "L is unit lower triangular"),
                  c("pivots_positive", M, "every dv_i is real and > 0"), c("form.shapes", FM, "every matrix and vector has the size the spec requires"), c(*EXACT)],
    "Q.nullity": [c("n_in_kernel", M, "A N = 0"), c("n_independent", M, "P N = 1, so the k columns of N are independent"),
                  c("range_rank", M, "R A Q = 1, so the range has dimension at least r"), c("dims_sum", M, "k + r = n"),
                  c("form.k_r_naturals", FM, "k and r are non-negative integers"), c("form.shapes", FM, "every matrix and vector has the size the spec requires"), c(*EXACT)],
    "QI.unitary": [c("rows_unit_norm", M, "every row has Hermitian norm 1 (diagonal of A A^H is 1)"),
                   c("rows_orthogonal", M, "distinct rows are orthogonal for the Hermitian product (off-diagonal of A A^H is 0)"),
                   c("form.shapes", FM, "every matrix and vector has the size the spec requires"), c(*EXACT)],
    "QI.spin": [c("det_m_one", M, "det M = 1"), c("lambda_from_m", M, "Lambda = lorentzOf M: M herm(x) M^H = herm(Lambda x) for all x"),
                c("lorentz_metric", M, "Lambda^T eta Lambda = eta", ["det_m_one", "lambda_from_m"]),
                c("orthochronous", M, "Lambda_00 > 0", ["det_m_one", "lambda_from_m"]),
                c("proper", M, "det Lambda = 1", ["det_m_one", "lambda_from_m"]),
                c("form.shapes", FM, "M is 2 x 2 over Q(i), Lambda is 4 x 4 over Q"), c(*EXACT)],
    "Fin.monoid": [c("associative", M, "T(T(a, b), c) = T(a, T(b, c)) for all a, b, c"), c("left_identity", M, "T(e, a) = a for all a"),
                   c("right_identity", M, "T(a, e) = a for all a"), c("form.table", FM, "T is an n x n table of integers in [0, n)"),
                   c("form.e_range", FM, "e is an integer in [0, n)")],
    "Q.singular": [c("x_nonzero", M, "x != 0"), c("kernel_vector", M, "A x = 0"), c("form.shapes", FM, "every matrix and vector has the size the spec requires"), c(*EXACT)],
    "Q.lp_optimal": [c("x_feasible", M, "x >= 0 and A x <= b"), c("y_dual_feasible", M, "y >= 0 and A^T y >= c"),
                     c("primal_value", M, "c.x = v"), c("dual_value", M, "b.y = v")],
    "Q.lp_infeasible": [c("y_nonneg", M, "y >= 0"), c("ya_nonneg", M, "y^T A >= 0"), c("yb_negative", M, "b.y < 0")],
    "Q.lp_unbounded": [c("x_feasible", M, "x >= 0 and A x <= b"), c("ray_nonneg", M, "r >= 0"),
                       c("ray_recession", M, "A r <= 0"), c("ray_improving", M, "c.r > 0")],
    "Q.lp_iis": [c("farkas_support", M, "y = 0 outside the listed rows"), c("farkas_nonneg", M, "y >= 0"),
                 c("farkas_ya_nonneg", M, "y^T A >= 0"), c("farkas_yb_negative", M, "b.y < 0"),
                 c("points_satisfy_kept", M, "the point for each listed row satisfies every other listed row"),
                 c("points_nonneg", M, "every point is >= 0"),
                 c("form.rows_in_range", FM, "rows are integers in [0, m)"), c("form.rows_distinct", FM, "rows are strictly increasing"),
                 c("form.one_point_per_row", FM, "one point per listed row"), c("form.point_length", FM, "each point has n entries")],
    "Q.coop_core_empty": [c("v_empty_zero", M, "v(empty coalition) = 0"), c("balanced", M, "every player's coalitions weigh 1 in total"),
                          c("weights_nonneg", M, "every weight lambda_S >= 0"), c("strict_gap", M, "sum_S lambda_S v(S) > v(N), strictly"),
                          c("form.masks_in_range", FM, "lambda masks are integers in [1, 2^n)"), c("form.masks_distinct", FM, "lambda masks are distinct")],
    "Q.coop_core_member": [c("v_empty_zero", M, "v(empty coalition) = 0"), c("efficiency", M, "sum_i x_i = v(N)"),
                           c("no_blocking", M, "x(S) >= v(S) for every coalition S"),
                           c("form.v_length", FM, "v lists 2^n values"), c("form.n_range", FM, "n is an integer in [1, 8]")],
    "Q.marg_lower": [c("dual_feasible", M, "M^T y <= c"), c("dual_value", M, "y.q = l"), c("attain_nonneg", M, "p_star >= 0"),
                     c("attain_matches_tables", M, "M p_star = q: p_star reproduces every table"),
                     c("attain_sums_to_one", M, "sum p_star = 1", ["attain_matches_tables"]),
                     c("attain_value", M, "c.p_star = l"),
                     c("bound_value", M, "l is the minimum of c.p over the class", ["dual_feasible", "dual_value", "attain_nonneg", "attain_matches_tables", "attain_value"]),
                     c("form.tables_distributions", FM, "every table is nonnegative and sums to one"),
                     c("form.bound_canonical", FM, "l is a canonical rational")],
    "Q.marg_upper": [c("dual_feasible", M, "M^T y >= c"), c("dual_value", M, "y.q = u"), c("attain_nonneg", M, "p_star >= 0"),
                     c("attain_matches_tables", M, "M p_star = q"), c("attain_sums_to_one", M, "sum p_star = 1", ["attain_matches_tables"]),
                     c("attain_value", M, "c.p_star = u"),
                     c("bound_value", M, "u is the maximum of c.p over the class", ["dual_feasible", "dual_value", "attain_nonneg", "attain_matches_tables", "attain_value"]),
                     c("form.tables_distributions", FM, "every table is nonnegative and sums to one"),
                     c("form.bound_canonical", FM, "u is a canonical rational")],
    "Q.marg_verdict": [c("lower_certificate", M, "(L, y_lower, p_lower) passes the Q.marg_lower conditions"),
                       c("upper_certificate", M, "(U, y_upper, p_upper) passes the Q.marg_upper conditions"),
                       c("verdict_matches", M, "verdict is accept iff tau < L, reject iff U < tau, abstain otherwise"),
                       c("form.verdict_values", FM, "verdict is one of accept, reject, abstain")],
    "Q.marg_nonidentified": [c("p_attain_nonneg", M, "p >= 0"), c("p_attain_matches_tables", M, "M p = q"),
                             c("p_attain_sums_to_one", M, "sum p = 1", ["p_attain_matches_tables"]),
                             c("p_prime_attain_nonneg", M, "p_prime >= 0"), c("p_prime_attain_matches_tables", M, "M p_prime = q"),
                             c("p_prime_attain_sums_to_one", M, "sum p_prime = 1", ["p_prime_attain_matches_tables"]),
                             c("targets_differ", M, "c.p != c.p_prime"), c("form.p_prime_length", FM, "p_prime has one entry per joint cell")],
    "Q.marg_no_joint": [c("farkas_ym_nonneg", M, "y^T M >= 0 on every joint cell"), c("farkas_yq_negative", M, "y.q < 0"),
                        c("form.keys", FM, "exactly the keys vars, scopes, tables, y")],
    "Q.game_pure_nash": [c("no_profitable_deviation", M, "no player gains by a unilateral pure deviation from p")],
    "Q.game_no_pure_nash": [c("every_profile_deviates", M, "every profile has a player with a profitable unilateral deviation")],
    "Q.game_mixed_nash": [c("sigma_is_mixed", M, "each sigma_i is a probability vector"),
                          c("no_profitable_deviation", M, "no player gains by switching to any pure strategy")],
    "Q.game_eps_nash": [c("sigma_is_mixed", M, "each sigma_i is a probability vector"),
                        c("no_deviation_beyond_eps", M, "no pure deviation gains more than eps")],
    "Q.game_dominated": [c("mixture_is_dist", M, "mu is a probability vector over player i's strategies"),
                         c("strictly_better_everywhere", M, "mu does strictly better than a against every opponent profile")],
    "Q.game_undominated": [c("belief_is_dist", M, "beta is a probability vector over profiles"),
                           c("best_response", M, "a is a best response of player i to beta")],
    "Q.game_pareto_efficient": [c("no_pareto_improvement", M, "no pure outcome is weakly better for all and strictly better for one")],
    "Q.game_pareto_dominated": [c("weakly_better_all", M, "q is weakly better than p for every player"),
                                c("strictly_better_one", M, "q is strictly better than p for some player")],
    "Q.game_correlated": [c("pi_is_dist", M, "pi is a probability vector over profiles"),
                          c("incentive_constraints", M, "no player gains by deviating from any recommendation")],
    "Q.game_not_correlated": [c("some_constraint_fails", M, "pi is not a distribution, or some incentive constraint fails")],
    "Q.game_zero_sum_value": [c("zero_sum", M, "u_1 = -u_0 at every profile"), c("sigma_is_mixed", M, "each sigma_i is a probability vector"),
                              c("guarantee_player0", M, "v <= player 0's payoff against every pure strategy of player 1"),
                              c("guarantee_player1", M, "player 0's payoff of every pure strategy against sigma_1 is <= v")],
    "Q.game_interval_accept": [c("box_ok", M, "lo <= hi entrywise"),
                               c("deviations_bounded", M, "for every unilateral deviation, hi at the deviation <= lo at p")],
    "Q.game_interval_reject": [c("box_ok", M, "lo <= hi entrywise"),
                               c("some_deviation_wins", M, "some unilateral deviation has lo above hi at p")],
    "Q.game_interval_abstain": [c("u_yes_in_box", M, "u_yes lies in the box"), c("u_yes_equilibrium", M, "p is a pure equilibrium under u_yes"),
                                c("u_no_in_box", M, "u_no lies in the box"), c("u_no_not_equilibrium", M, "p is not a pure equilibrium under u_no")],
    "Q.vote_condorcet_winner": [c("ballots_valid", M, "every ballot ranks all n alternatives once"),
                                c("beats_every_other", M, "x beats every other alternative by a strict majority"),
                                c("form.alternatives_range", FM, "ballot entries are alternatives in [0, n)"),
                                c("form.counts", FM, "counts are nonnegative integers"), c("form.n_range", FM, "n is an integer in [1, 6]")],
    "Q.vote_no_condorcet": [c("ballots_valid", M, "every ballot ranks all n alternatives once"),
                            c("defeater_differs", M, "every alternative's defeater is another alternative"),
                            c("defeater_beats_or_ties", M, "every alternative's defeater beats or ties it (margin x over w(x) <= 0)"),
                            c("form.defeaters_distinct", FM, "defeater entries name distinct alternatives"),
                            c("form.some_voter", FM, "the profile has at least one voter: counts, when given, do not add up to 0")],
    "Q.vote_plurality": [c("ballots_valid", M, "every ballot ranks all n alternatives once"), c("winner_set_exact", M, "W is exactly the plurality winner set")],
    "Q.vote_copeland": [c("ballots_valid", M, "every ballot ranks all n alternatives once"), c("winner_set_exact", M, "W is exactly the Copeland winner set")],
    "Q.vote_borda": [c("ballots_valid", M, "every ballot ranks all n alternatives once"), c("winner_set_exact", M, "W is exactly the Borda winner set"),
                     c("scores_match", M, "the optional scores field equals the recomputed Borda scores")],
    "Q.vote_manipulable": [c("ballots_valid", M, "every ballot ranks all n alternatives once"),
                           c("tiebreak_ranking", M, "the tie-break order is a ranking of all n alternatives"),
                           c("voter_exists", M, "the voter is an index of the profile"),
                           c("misreport_valid", M, "the misreport is a ranking of all n alternatives"),
                           c("misreport_gains", M, "the misreport gives an outcome the voter strictly prefers")],
    "Q.vote_not_manipulable": [c("ballots_valid", M, "every ballot ranks all n alternatives once"),
                               c("tiebreak_ranking", M, "the tie-break order is a ranking of all n alternatives"),
                               c("voter_exists", M, "the voter is an index of the profile"),
                               c("no_misreport_gains", M, "no ranking reported by the voter gives an outcome the voter strictly prefers"),
                               c("form.dictator_key", FM, "a dictator index is given exactly for the dictator rule"),
                               c("form.dictator_is_voter", FM, "the dictator is an index of the profile")],
    "B.sat_unsat": [c("rup_steps", M, "every step's hints, unit-propagated on the negated clause, reach a conflict"),
                    c("derives_empty", M, "some step derives the empty clause"),
                    c("form.no_literal_zero", FM, "no literal is 0"), c("form.var_range", FM, "every variable is in [1, nvars]"),
                    c("form.ids_increase", FM, "step ids strictly increase"), c("form.hint_order", FM, "every hint names an earlier id")],
    "B.arrow_base": [c("rup_steps", M, "every step's hints reach a conflict on the pinned Arrow CNF"),
                     c("derives_empty", M, "some step derives the empty clause"),
                     c("form.pinned_instance", FM, "voters and alternatives name a pinned DIMACS instance"),
                     c("form.iia_mode", FM, "iia_mode is all")],
    "Q.mod_conditional": [c("form.tau_nonneg", FM, "tau >= 0 (the decoder refuses a negative tau)"), c("consistent", M, "a Lawvere metric with the stated distances and a 1-Lipschitz response through the observations exists"),
                          c("lower_exact", M, "L is the exact lower bound at x"), c("upper_exact", M, "U is the exact upper bound at x"),
                          c("verdict_matches", M, "the verdict is KanBounds.diagnose of (L, U, tau)"),
                          c("form.verdict_values", FM, "verdict is one of accept, reject, abstain")],
    "Q.mod_contrast": [c("form.tau_nonneg", FM, "tau >= 0 (the decoder refuses a negative tau)"), c("consistent", M, "both strata admit a Lawvere metric and a consistent response"),
                       c("bounds_exact", M, "L1, U1, L2, U2 are the exact bounds at x"),
                       c("verdict_matches", M, "the verdict is the contrast verdict of the four bounds and tau")],
    "Q.game_ess": [c("x_is_dist", M, "x >= 0 and its entries add up to 1"),
                   c("x_best_reply", M, "no strategy earns more against x than x does"),
                   c("best_replies_listed", M, "B lists every strategy that earns as much against x as x does, and no other one"),
                   c("ldl_product", M, "L diag(dv) L^T is minus the symmetric part of A in the directions from the first strategy of B to the others"),
                   c("l_unit_lower", M, "L is unit lower triangular"), c("pivots_positive", M, "every dv_i > 0"),
                   c("form.shapes", FM, "A is square with 1 to 16 strategies, x has one entry for each, L and dv have the size of B without its first, exactly the keys of the kind"),
                   c("form.best_replies", FM, "B lists at least one strategy, strictly increasing, each in range"), c(*EXACT)],
    "Q.game_not_ess": [c("x_is_dist", M, "x >= 0 and its entries add up to 1"), c("y_is_dist", M, "y >= 0 and its entries add up to 1"),
                       c("y_differs", M, "y is not x"),
                       c("y_refutes", M, "y earns more than x against x, or as much against x and at least as much as x against y"),
                       c("form.shapes", FM, "A is square with 1 to 16 strategies, x and y have one entry for each, exactly the keys of the kind"), c(*EXACT)],
    "Q.game_potential": [c("potential_exact", M, "for every single change of strategy, pot changes by exactly what the deviating player gains"),
                         c("p_maximizes", M, "no entry of pot is larger than the one at p"),
                         c("form.shapes", FM, "1 to 6 players, at most 4096 profiles, one payoff table for each player and one table pot with an entry for each profile, exactly the keys of the kind"),
                         c("form.ranges", FM, "p names one strategy in range for each player"), c(*EXACT)],
    "Q.game_no_potential": [c("loop_sum_nonzero", M, "the movers' gains along the loop, i to a, j to b, i back, j back, do not add up to 0"),
                            c("form.shapes", FM, "1 to 6 players, at most 4096 profiles, one payoff table for each player with an entry for each profile, exactly the keys of the kind"),
                            c("form.ranges", FM, "i and j are players, a and b strategies of theirs, p names one strategy in range for each player"), c(*EXACT)],
    "Q.img_stack": [c("factor_covers_kernel", M, "where a stage lists weights, their absolute values add up to at most its factor L"),
                    c("source_supported", M, "an exact stage has a proved error, a rounding stage a proved or a measured one, any other stage a declared or a measured one"),
                    c("rounding_covered", M, "a rounding stage whose error is called proved has an error of at least 1/2"),
                    c("scope_covered", M, "a claim about all inputs rests on no measured error"),
                    c("bound_exact", M, "U is the bound of the start error, the errors and the factors"),
                    c("measured_within_bound", M, "M <= U"),
                    c("dominant_first_largest", M, "dominant is the first stage whose own error times the factors after it is largest"),
                    c("verdict_matches", M, "pass iff U < t, fail iff t < M, abstain otherwise (equality abstains)"),
                    c("form.nonneg", FM, "d0, U, M, t and every e and L are nonnegative"),
                    c("form.shapes", FM, "1 to 64 stages, one entry for each stage in every list, at most 400 weights in all, dominant in 0..63, exactly the keys of the kind"),
                    c("form.words", FM, "every kind, source, scope and verdict is a word of its list"), c(*EXACT)],
    "Q.img_grid": [c("x_partition", M, "the columns of tiles start at 0, each starts where the one before it ends, none is empty, the last ends at W"),
                   c("y_partition", M, "the rows of tiles start at 0, each starts where the one before it ends, none is empty, the last ends at H"),
                   c("x_factor", M, "fx times the width of its level is W"), c("y_factor", M, "fy times the height of its level is H"),
                   c("form.shapes", FM, "1 to 4096 cells on each axis with as many ends as starts, at most 32 levels with one size and one pair of factors each, exactly the keys of the kind"),
                   c("form.positive_sizes", FM, "image and level sizes are whole numbers from 1 to 2^53 - 1, starts and ends of cells from 0"), c(*EXACT)],
}

# ---------------------------------------------------------------- hand tags: (source, fault, spec, breaks, note)
COOP = "python/faults/coop/faults.toml"
IIS = "python/faults/iis/faults.toml"
SAT = "python/faults/sat/faults.toml"
VOT = "python/faults/voting/faults.toml"
Z3 = "tools/independent/fixtures/z3/faults.toml"
RS = "tools/rust_spec_sabotage.py"
RSAT = "tools/rust_sat_sabotage.py"
F0 = "python/faults/f0/faults.toml"
MG = "python/faults/marginal/faults.toml"
AL = "python/faults/alone/faults.toml"
MOD = "python/check_moderation.py"
EVO = "python/faults/evolution/faults.toml"
EVC = "python/check_evolution.py"
# stability and potentials: (kind, certificate, corruption, the one condition it breaks). Each is a row of PLANTED in
# check_evolution.py, <certificate>/<corruption>, and a file of python/faults/evolution, <kind without Q.game_>_<corruption>.
EVOLUTION = [
    ("Q.game_ess", "hawk_dove_mixed", "x_scaled", "x_is_dist"),
    ("Q.game_ess", "hawk_dove_mixed", "x_negative", "x_is_dist"),
    ("Q.game_ess", "dilemma_defect", "better_reply_ignored", "x_best_reply"),
    ("Q.game_ess", "dilemma_defect", "best_reply_omitted", "best_replies_listed"),
    ("Q.game_ess", "hawk_dove_mixed", "wrong_pivot", "ldl_product"),
    ("Q.game_ess", "rps_win_counts_more", "factor_not_unit", "l_unit_lower"),
    ("Q.game_ess", "tie_second_condition", "second_condition_fails", "pivots_positive"),
    ("Q.game_ess", "rps_win_counts_more", "zero_pivot", "pivots_positive"),
    ("Q.game_ess", "hawk_dove_mixed", "decimal", "form.exact_rationals"),
    ("Q.game_ess", "hawk_dove_mixed", "row_missing", "form.shapes"),
    ("Q.game_ess", "hawk_dove_mixed", "best_replies_unordered", "form.best_replies"),
    ("Q.game_not_ess", "rps_uniform_not_stable", "x_scaled", "x_is_dist"),
    ("Q.game_not_ess", "hawks_invaded_by_dove", "x_negative", "x_is_dist"),
    ("Q.game_not_ess", "hawks_invaded_by_dove", "y_scaled", "y_is_dist"),
    ("Q.game_not_ess", "hawks_invaded_by_dove", "y_negative", "y_is_dist"),
    ("Q.game_not_ess", "hawks_invaded_by_dove", "same_strategy", "y_differs"),
    ("Q.game_not_ess", "hawks_invaded_by_dove", "y_loses", "y_refutes"),
    ("Q.game_not_ess", "coordination_mixed_not_stable", "not_reduced", "form.exact_rationals"),
    ("Q.game_not_ess", "hawks_invaded_by_dove", "mixture_short", "form.shapes"),
    ("Q.game_potential", "stag_hunt_hare", "one_payoff_changed", "potential_exact"),
    ("Q.game_potential", "stag_hunt_hare", "not_a_maximizer", "p_maximizes"),
    ("Q.game_potential", "stag_hunt_hare", "decimal", "form.exact_rationals"),
    ("Q.game_potential", "stag_hunt_hare", "table_short", "form.shapes"),
    ("Q.game_potential", "stag_hunt_hare", "strategy_out_of_range", "form.ranges"),
    ("Q.game_no_potential", "matching_pennies", "loop_closes", "loop_sum_nonzero"),
    ("Q.game_no_potential", "matching_pennies", "one_player", "loop_sum_nonzero"),
    ("Q.game_no_potential", "matching_pennies", "not_reduced", "form.exact_rationals"),
    ("Q.game_no_potential", "matching_pennies", "table_short", "form.shapes"),
    ("Q.game_no_potential", "matching_pennies", "player_out_of_range", "form.ranges"),
]
IMG = "python/faults/imaging/faults.toml"
IMC = "python/check_imaging_specs.py"
# imaging: (certificate, corruption, the one condition it breaks). Each is a row of PLANTED in check_imaging_specs.py and a
# file of python/faults/imaging.
IMAGING = [
    ("stack_pass", "swapped_order", "bound_exact"),
    ("stack_pass", "last_stage_dropped", "bound_exact"),
    ("stack_pass", "factor_understated", "factor_covers_kernel"),
    ("stack_pass", "round_without_error", "rounding_covered"),
    ("stack_pass", "scope_exceeds_evidence", "scope_covered"),
    ("stack_pass", "proved_without_theorem", "source_supported"),
    ("stack_pass", "measured_exceeds_bound", "measured_within_bound"),
    ("stack_pass", "dominant_wrong", "dominant_first_largest"),
    ("stack_pass", "dominant_not_first", "dominant_first_largest"),
    ("stack_pass", "tie_claimed_pass", "verdict_matches"),
    ("stack_pass", "tie_claimed_fail", "verdict_matches"),
    ("stack_pass", "error_negative", "form.nonneg"),
    ("stack_pass", "weights_missing", "form.shapes"),
    ("stack_pass", "kind_unknown", "form.words"),
    ("stack_pass", "error_decimal", "form.exact_rationals"),
    ("stack_pass", "error_not_reduced", "form.exact_rationals"),
    ("grid_small", "gap", "x_partition"),
    ("grid_small", "overlap", "x_partition"),
    ("grid_small", "empty_column", "x_partition"),
    ("grid_small", "end_short", "x_partition"),
    ("grid_small", "row_overlap", "y_partition"),
    ("grid_100001", "factor_rounded", "x_factor"),
    ("grid_small", "row_factor", "y_factor"),
    ("grid_small", "row_end_missing", "form.shapes"),
    ("grid_small", "level_width_zero", "form.positive_sizes"),
    ("grid_small", "factor_not_reduced", "form.exact_rationals"),
]
HAND = [
    (COOP, "coop_cover_twice", "Q.coop_core_empty", ["balanced"]), (COOP, "coop_negative_weight", "Q.coop_core_empty", ["weights_nonneg"]),
    (COOP, "coop_tie_no_gap", "Q.coop_core_empty", ["strict_gap"]), (COOP, "coop_tie_true_claim", "Q.coop_core_empty", ["strict_gap"]),
    (COOP, "coop_alloc_over", "Q.coop_core_member", ["efficiency"]), (COOP, "coop_alloc_blocked", "Q.coop_core_member", ["no_blocking"]),
    (COOP, "coop_member_of_empty_core", "Q.coop_core_member", ["no_blocking"]), (COOP, "coop_v_empty_nonzero", "Q.coop_core_empty", ["v_empty_zero"]),
    (COOP, "coop_mask_out_of_range", "Q.coop_core_empty", ["form.masks_in_range"]), (COOP, "coop_mask_zero", "Q.coop_core_empty", ["form.masks_in_range"]),
    (COOP, "coop_mask_repeated", "Q.coop_core_empty", ["form.masks_distinct"]), (COOP, "coop_v_short", "Q.coop_core_member", ["form.v_length"]),
    (COOP, "coop_n_too_large", "Q.coop_core_member", ["form.n_range"]),
    (IIS, "iis_not_minimal", "Q.lp_iis", ["points_satisfy_kept"]), (IIS, "iis_farkas_tie_zero", "Q.lp_iis", ["farkas_yb_negative"]),
    (IIS, "iis_bad_farkas", "Q.lp_iis", ["farkas_ya_nonneg"]), (IIS, "iis_farkas_outside_rows", "Q.lp_iis", ["farkas_support"]),
    (IIS, "iis_negative_farkas_feasible", "Q.lp_iis", ["farkas_nonneg"]), (IIS, "iis_point_violates_kept", "Q.lp_iis", ["points_satisfy_kept"]),
    (IIS, "iis_point_negative", "Q.lp_iis", ["points_nonneg"]), (IIS, "iis_feasible_claim", "Q.lp_iis", ["farkas_yb_negative"]),
    (IIS, "iis_point_missing", "Q.lp_iis", ["form.one_point_per_row"]), (IIS, "iis_row_out_of_range", "Q.lp_iis", ["form.rows_in_range"]),
    (IIS, "iis_rows_repeated", "Q.lp_iis", ["form.rows_distinct"]), (IIS, "iis_point_wrong_length", "Q.lp_iis", ["form.point_length"]),
    (SAT, "sat_hint_later", "B.sat_unsat", ["form.hint_order"]), (SAT, "sat_hint_short", "B.sat_unsat", ["rup_steps"]),
    (SAT, "sat_flipped_literal", "B.sat_unsat", ["rup_steps"]), (SAT, "sat_no_empty", "B.sat_unsat", ["derives_empty"]),
    (SAT, "sat_input_deleted", "B.sat_unsat", ["rup_steps"]), (SAT, "sat_literal_zero", "B.sat_unsat", ["form.no_literal_zero"]),
    (SAT, "sat_step_literal_zero", "B.sat_unsat", ["form.no_literal_zero"]), (SAT, "sat_id_reused", "B.sat_unsat", ["form.ids_increase"]),
    (SAT, "sat_lrat_on_drop_iia", "B.sat_unsat", ["rup_steps"]), (SAT, "arrow_hint_short", "B.arrow_base", ["rup_steps"]),
    (SAT, "arrow_iia_chain", "B.arrow_base", ["form.iia_mode"]), (SAT, "arrow_two_alternatives", "B.arrow_base", ["form.pinned_instance"]),
    (SAT, "arrow_voters_swapped", "B.arrow_base", ["rup_steps"]),
    (VOT, "vote_self_defeater", "Q.vote_no_condorcet", ["defeater_differs"]), (VOT, "vote_losing_defeater", "Q.vote_no_condorcet", ["defeater_beats_or_ties"]),
    (VOT, "vote_defeater_missing", "Q.vote_no_condorcet", ["defeater_differs"]), (VOT, "vote_cycle_only", "Q.vote_no_condorcet", ["defeater_beats_or_ties"]),
    (VOT, "vote_condorcet_wrong_x", "Q.vote_condorcet_winner", ["beats_every_other"]), (VOT, "vote_counts_swapped", "Q.vote_condorcet_winner", ["beats_every_other"]),
    (VOT, "vote_condorcet_tie_claimed", "Q.vote_condorcet_winner", ["beats_every_other"]), (VOT, "vote_ballot_repeat", "Q.vote_condorcet_winner", ["ballots_valid"]),
    (VOT, "vote_ballot_short", "Q.vote_plurality", ["ballots_valid"]), (VOT, "vote_alt_out_of_range", "Q.vote_condorcet_winner", ["form.alternatives_range"]),
    (VOT, "vote_count_negative", "Q.vote_condorcet_winner", ["form.counts"]), (VOT, "vote_n_too_large", "Q.vote_condorcet_winner", ["form.n_range"]),
    (VOT, "vote_defeater_key_repeated", "Q.vote_no_condorcet", ["form.defeaters_distinct"]),
    (VOT, "vote_plurality_one_of_tie", "Q.vote_plurality", ["winner_set_exact"]), (VOT, "vote_copeland_all", "Q.vote_copeland", ["winner_set_exact"]),
    (VOT, "vote_borda_condorcet_claimed", "Q.vote_borda", ["winner_set_exact"]), (VOT, "vote_borda_scores_wrong", "Q.vote_borda", ["scores_match"]),
    (VOT, "vote_misreport_no_change", "Q.vote_manipulable", ["misreport_gains"]), (VOT, "vote_misreport_other_voter", "Q.vote_manipulable", ["misreport_gains"]),
    (VOT, "vote_misreport_not_ranking", "Q.vote_manipulable", ["misreport_valid"]), (VOT, "vote_tiebreak_not_ranking", "Q.vote_manipulable", ["tiebreak_ranking"]),
    (VOT, "vote_voter_out_of_range", "Q.vote_manipulable", ["voter_exists"]), (VOT, "vote_not_manipulable_false", "Q.vote_not_manipulable", ["no_misreport_gains"]),
    (VOT, "vote_dictator_key_missing", "Q.vote_not_manipulable", ["form.dictator_key"]),
    (VOT, "vote_no_voters", "Q.vote_no_condorcet", ["form.some_voter"]),
    (VOT, "vote_dictator_not_a_voter", "Q.vote_not_manipulable", ["form.dictator_is_voter"]),
    # F0 schema faults
    (F0, "f0_inv_b_short", "Q.inverse", ["form.shapes"]), (F0, "f0_det_swap_out_of_range", "Q.det", ["form.swaps"]),
    (F0, "f0_det_swaps_empty", "Q.det", ["form.swaps"]), (F0, "f0_null_k_negative", "Q.nullity", ["form.k_r_naturals"]),
    (F0, "f0_unit_not_square", "QI.unitary", ["form.shapes"]), (F0, "f0_spin_m_not_2x2", "QI.spin", ["form.shapes"]),
    (F0, "f0_mon_entry_out_of_range", "Fin.monoid", ["form.table"]), (F0, "f0_mon_e_out_of_range", "Fin.monoid", ["form.e_range"]),
    (MG, "marg_lower_table_not_distribution", "Q.marg_lower", ["form.tables_distributions"]),
    (AL, "coop_member_v_empty_negative", "Q.coop_core_member", ["v_empty_zero"]),
    (AL, "marg_upper_table_not_distribution", "Q.marg_upper", ["form.tables_distributions"]),
    (AL, "game_mixed_sigma_scaled", "Q.game_mixed_nash", ["sigma_is_mixed"]),
    (AL, "game_eps_sigma_scaled", "Q.game_eps_nash", ["sigma_is_mixed"]),
    (AL, "game_dominated_mu_scaled", "Q.game_dominated", ["mixture_is_dist"]),
    (AL, "game_undominated_beta_scaled", "Q.game_undominated", ["belief_is_dist"]),
    (AL, "game_correlated_pi_scaled", "Q.game_correlated", ["pi_is_dist"]),
    (AL, "game_zs_not_zero_sum", "Q.game_zero_sum_value", ["zero_sum"]),
    (AL, "game_zs_sigma_scaled", "Q.game_zero_sum_value", ["sigma_is_mixed"]),
    (AL, "game_zs_guarantee0", "Q.game_zero_sum_value", ["guarantee_player0"]),
    (AL, "game_zs_guarantee1", "Q.game_zero_sum_value", ["guarantee_player1"]),
    (AL, "game_accept_box_inverted", "Q.game_interval_accept", ["box_ok"]),
    (AL, "game_reject_box_inverted", "Q.game_interval_reject", ["box_ok"]),
    (AL, "game_abstain_yes_out_of_box", "Q.game_interval_abstain", ["u_yes_in_box"]),
    (AL, "game_abstain_yes_not_eq", "Q.game_interval_abstain", ["u_yes_equilibrium"]),
    (AL, "game_abstain_no_out_of_box", "Q.game_interval_abstain", ["u_no_in_box"]),
    (AL, "game_abstain_no_is_eq", "Q.game_interval_abstain", ["u_no_not_equilibrium"]),
    (AL, "game_pareto_q_worse_for_one", "Q.game_pareto_dominated", ["weakly_better_all"]),
    (AL, "game_pareto_q_equals_p", "Q.game_pareto_dominated", ["strictly_better_one"]),
    (AL, "vote_nocond_ballot_repeat", "Q.vote_no_condorcet", ["ballots_valid"]),
    (AL, "vote_copeland_ballot_repeat", "Q.vote_copeland", ["ballots_valid"]),
    (AL, "vote_borda_ballot_repeat", "Q.vote_borda", ["ballots_valid"]),
    (AL, "vote_manip_ballot_repeat", "Q.vote_manipulable", ["ballots_valid"]),
    (AL, "vote_notmanip_ballot_repeat", "Q.vote_not_manipulable", ["ballots_valid"]),
    (AL, "vote_notmanip_tiebreak_not_ranking", "Q.vote_not_manipulable", ["tiebreak_ranking"]),
    (AL, "vote_notmanip_voter_out_of_range", "Q.vote_not_manipulable", ["voter_exists"]),
    (AL, "arrow_no_empty", "B.arrow_base", ["derives_empty"]),
    (AL, "mod_cond_tau_negative", "Q.mod_conditional", ["form.tau_nonneg"]),
    (AL, "mod_cond_lower_not_exact", "Q.mod_conditional", ["lower_exact"]),
    (AL, "mod_cond_upper_not_exact", "Q.mod_conditional", ["upper_exact"]),
    (AL, "mod_contrast_tau_negative", "Q.mod_contrast", ["form.tau_nonneg"]),
    (AL, "mod_contrast_bound_not_exact", "Q.mod_contrast", ["bounds_exact"]),
    # G5 structural corruptions: form conditions
    # Z3 manifest faults on registry specs (s0a integration request 2)
    (Z3, "g5_fixture_wrong_result", "Q.unique_solve", ["solves"]),
    (Z3, "z3_game_pareto_dominated_cooperate", "Q.game_pareto_dominated", ["strictly_better_one"]),
    (Z3, "z3_game_value_off", "Q.game_zero_sum_value", ["guarantee_player0"]),
    (Z3, "z3_game_abstain_on_accept", "Q.game_interval_abstain", ["u_no_not_equilibrium"]),
    # check_moderation.py built-in faults (PLANTED): <certificate>/<corruption>
    (MOD, "dose_contrast_tie/verdict_to_accept", "Q.mod_contrast", ["verdict_matches"]),
    (MOD, "dose_cond_tie/verdict_to_accept", "Q.mod_conditional", ["verdict_matches"]),
    (MOD, "dose_contrast_accept/bound_off_by_one", "Q.mod_contrast", ["bounds_exact"]),
    (MOD, "dose_cond_reject/bound_off_by_one", "Q.mod_conditional", ["upper_exact"]),
    (MOD, "dose_contrast_accept/strata_swapped", "Q.mod_contrast", ["bounds_exact"]),
    (MOD, "dose_contrast_accept/triangle_broken", "Q.mod_contrast", ["consistent"]),
    (MOD, "dose_cond_accept/inconsistent_value", "Q.mod_conditional", ["consistent"]),
    *[(EVO, f"{sid[7:]}_{fault}", sid, [cond]) for sid, _stem, fault, cond in EVOLUTION],
    *[(EVC, f"{stem}/{fault}", sid, [cond]) for sid, stem, fault, cond in EVOLUTION],
    (Z3, "z3_game_ess_neutral", "Q.game_ess", ["pivots_positive"]),
    (Z3, "z3_game_not_ess_y_stays_out", "Q.game_not_ess", ["y_refutes"]),
    (Z3, "z3_game_potential_sign_reversed", "Q.game_potential", ["potential_exact"]),
    (Z3, "z3_game_no_potential_congestion", "Q.game_no_potential", ["loop_sum_nonzero"]),
    *[(IMG, f"{stem[:stem.index('_')]}_{fault}", "Q.img_" + stem[:stem.index("_")], [cond]) for stem, fault, cond in IMAGING],
    *[(IMC, f"{stem}/{fault}", "Q.img_" + stem[:stem.index("_")], [cond]) for stem, fault, cond in IMAGING],
    (Z3, "z3_img_bound_not_reached", "Q.img_stack", ["bound_exact"]),
    (Z3, "z3_img_between_claimed_fail", "Q.img_stack", ["verdict_matches"]),
    (Z3, "z3_img_cell_leaves_image", "Q.img_grid", ["x_partition"]), (Z3, "z3_img_cells_shuffled", "Q.img_grid", ["x_partition"]),
    (Z3, "z3_img_factor_inverted", "Q.img_grid", ["y_factor"]),
    # s0c's 15 new Z3 faults (branch v19-gaps-z3), tags computed by tools/condition_eval.py on its HEAD files
    (Z3, "z3_inv_entry_off", "Q.inverse", ["product_identity"]),
    (Z3, "z3_inv_singular_a", "Q.inverse", ["product_identity"]),
    (Z3, "z3_det_off_by_one", "Q.det", ["d_diag_product"]),
    (Z3, "z3_det_pivot_sign", "Q.det", ["d_diag_product"]),
    (Z3, "z3_nullity_k_r_shifted", "Q.nullity", ["n_independent", "range_rank"]),
    (Z3, "z3_nullity_r_high", "Q.nullity", ["dims_sum", "range_rank"]),
    (Z3, "z3_singular_x_zero", "Q.singular", ["x_nonzero"]),
    (Z3, "z3_singular_identity", "Q.singular", ["kernel_vector"]),
    (Z3, "z3_unitary_entry_doubled", "QI.unitary", ["rows_orthogonal", "rows_unit_norm"]),
    (Z3, "z3_spin_i_times_m", "QI.spin", ["det_m_one"]),
    (Z3, "z3_spin_lambda_off", "QI.spin", ["lambda_from_m", "lorentz_metric", "proper"]),
    (Z3, "z3_monoid_not_assoc", "Fin.monoid", ["associative"]),
    (Z3, "z3_monoid_wrong_identity", "Fin.monoid", ["left_identity", "right_identity"]),
    (Z3, "z3_marg_lower_too_high", "Q.marg_lower", ["attain_value", "bound_value", "dual_value"]),
    (Z3, "z3_marg_lower_too_low", "Q.marg_lower", ["attain_value", "bound_value", "dual_value"]),
    # Z3 fixtures outside the evaluator's specs
    (Z3, "z3_refuse_float", "Q.unique_solve", ["form.exact_rationals"]), (Z3, "g5_fixture_float", "Q.unique_solve", ["form.exact_rationals"]),
    (Z3, "z3_game_pure_at_cooperate", "Q.game_pure_nash", ["no_profitable_deviation"]),
    (Z3, "z3_game_no_pure_but_tie", "Q.game_no_pure_nash", ["every_profile_deviates"]),
    (Z3, "z3_game_mixed_off", "Q.game_mixed_nash", ["no_profitable_deviation"]),
    (Z3, "z3_game_eps_too_small", "Q.game_eps_nash", ["no_deviation_beyond_eps"]),
    (Z3, "z3_game_undominated_cooperate", "Q.game_undominated", ["best_response"]),
    (Z3, "z3_game_dominated_raised_row", "Q.game_dominated", ["strictly_better_everywhere"]),
    (Z3, "z3_game_pareto_efficient_defect", "Q.game_pareto_efficient", ["no_pareto_improvement"]),
    (Z3, "z3_game_corr_shifted", "Q.game_correlated", ["incentive_constraints"]),
    (Z3, "z3_game_notcorr_valid", "Q.game_not_correlated", ["some_constraint_fails"]),
    (Z3, "z3_game_accept_on_abstain", "Q.game_interval_accept", ["deviations_bounded"]),
    (Z3, "z3_game_reject_on_abstain", "Q.game_interval_reject", ["some_deviation_wins"]),
    (Z3, "z3_mod_contrast_tie_accept", "Q.mod_contrast", ["verdict_matches"]), (Z3, "z3_mod_cond_tie_accept", "Q.mod_conditional", ["verdict_matches"]),
    (Z3, "z3_mod_contrast_swapped", "Q.mod_contrast", ["verdict_matches"]), (Z3, "z3_mod_not_metric", "Q.mod_contrast", ["consistent"]),
    (Z3, "z3_mod_inconsistent", "Q.mod_conditional", ["consistent"]),
    (Z3, "z3_vote_cycle_only", "Q.vote_no_condorcet", ["defeater_beats_or_ties"]), (Z3, "z3_vote_condorcet_wrong_x", "Q.vote_condorcet_winner", ["beats_every_other"]),
    (Z3, "z3_vote_counts_swapped", "Q.vote_condorcet_winner", ["beats_every_other"]), (Z3, "z3_vote_condorcet_tie_claimed", "Q.vote_condorcet_winner", ["beats_every_other"]),
    (Z3, "z3_vote_ballot_repeat", "Q.vote_condorcet_winner", ["ballots_valid"]), (Z3, "z3_vote_ballot_short", "Q.vote_plurality", ["ballots_valid"]),
    (Z3, "z3_vote_plurality_one_of_tie", "Q.vote_plurality", ["winner_set_exact"]), (Z3, "z3_vote_copeland_all", "Q.vote_copeland", ["winner_set_exact"]),
    (Z3, "z3_vote_borda_condorcet_claimed", "Q.vote_borda", ["winner_set_exact"]), (Z3, "z3_vote_misreport_other_voter", "Q.vote_manipulable", ["misreport_gains"]),
    (Z3, "z3_vote_tiebreak_not_ranking", "Q.vote_manipulable", ["tiebreak_ranking"]), (Z3, "z3_vote_voter_out_of_range", "Q.vote_manipulable", ["voter_exists"]),
    (Z3, "z3_vote_not_manipulable_false", "Q.vote_not_manipulable", ["no_misreport_gains"]),
    (Z3, "z3_iis_not_minimal", "Q.lp_iis", ["points_satisfy_kept"]), (Z3, "z3_iis_feasible_claim", "Q.lp_iis", ["farkas_yb_negative"]),
    (Z3, "z3_iis_row_out_of_range", "Q.lp_iis", ["form.rows_in_range"]), (Z3, "z3_iis_rows_repeated", "Q.lp_iis", ["form.rows_distinct"]),
    (Z3, "z3_sat_drop_transitivity", "B.sat_unsat", ["rup_steps"]), (Z3, "z3_sat_drop_pareto", "B.sat_unsat", ["rup_steps"]),
    (Z3, "z3_sat_drop_iia", "B.sat_unsat", ["rup_steps"]), (Z3, "z3_sat_drop_nondictator", "B.sat_unsat", ["rup_steps"]),
    (Z3, "z3_sat_input_deleted", "B.sat_unsat", ["rup_steps"]), (Z3, "z3_sat_lrat_on_drop_iia", "B.sat_unsat", ["rup_steps"]),
    (Z3, "z3_sat_arrow_unpinned", "B.arrow_base", ["form.pinned_instance"]),
    # Rust sabotage cases: the condition the weakened Rust form check stops enforcing
    (RS, "voting alternative range widened", "Q.vote_condorcet_winner", ["form.alternatives_range"]),
    (RS, "coalition mask repeats allowed", "Q.coop_core_empty", ["form.masks_distinct"]),
    (RS, "moderation verdict set widened", "Q.mod_conditional", ["form.verdict_values"]),
    (RS, "value check added: defeater d != x", "Q.vote_no_condorcet", ["defeater_differs"]),
    (RS, "IIS row order loosened to nondecreasing", "Q.lp_iis", ["form.rows_distinct"]),
    (RS, "IIS point count loosened", "Q.lp_iis", ["form.one_point_per_row"]),
    (RS, "value check added: IIS Farkas entries nonnegative", "Q.lp_iis", ["farkas_nonneg"]),
    (RS, "marginal table sum unchecked", "Q.marg_lower", ["form.tables_distributions"]),
    (RS, "marg_upper bound not decoded", "Q.marg_upper", ["form.bound_canonical"]),
    (RS, "marg_lower bound not decoded", "Q.marg_lower", ["form.bound_canonical"]),
    (RS, "marg_verdict verdict set widened", "Q.marg_verdict", ["form.verdict_values"]),
    (RS, "marg_nonidentified p_prime length unchecked", "Q.marg_nonidentified", ["form.p_prime_length"]),
    (RS, "marg_no_joint key set widened", "Q.marg_no_joint", ["form.keys"]),
    (RS, "value check added: marg_nonidentified p != p_prime", "Q.marg_nonidentified", ["targets_differ"]),
    (RSAT, "literal 0 accepted", "B.sat_unsat", ["form.no_literal_zero"]),
    (RSAT, "variable range unchecked", "B.sat_unsat", ["form.var_range"]),
    (RSAT, "step ids need not increase", "B.sat_unsat", ["form.ids_increase"]),
    (RSAT, "hint order unchecked", "B.sat_unsat", ["form.hint_order"]),
    (RSAT, "IIA encoding widened", "B.arrow_base", ["form.iia_mode"]),
    (RSAT, "value check added: the last step must be the empty clause", "B.sat_unsat", ["derives_empty"]),
]
NOTES = {
    "value check added": "a value check added to the Rust form check shows the fault passes the form check; the condition is the value the fault breaks",
}
OUT_OF_SCOPE = [
    (Z3, "z3_farkas_path_feasible", "a Marginal.lean model claim, not a registry certificate"),
    (Z3, "z3_farkas_triangle_consistent", "a Marginal.lean model claim, not a registry certificate"),
    (Z3, "z3_glue_pr_box", "a Marginal.lean model claim, not a registry certificate"),
    (Z3, "z3_farkas_planted_lean", "a Marginal.lean model claim, not a registry certificate"),
    (Z3, "g5_fixture_stale_hash_x_wrong", "an envelope corruption (stale sha256): refused before any spec condition is read"),
    (Z3, "g5_fixture_unknown_spec", "spec_id Q.magic is not in the registry: tests the scope refusal"),
]
LOOSE = {"tools/independent/fixtures/arb": "an Arb enclosure fixture of a numeric display claim, not a registry certificate",
         "tools/independent/fixtures/cadabra": "a Cadabra tensor identity fixture, not a registry certificate",
         "tools/independent/fixtures/sage": "a Sage homology fixture, not a registry certificate"}

# v0.1.9 step 0 integration: the Rust re-check sabotage cases (RECHECK_CASES of tools/rust_spec_sabotage.py, s0d).
# Each weakens one condition of a spec's Rust re-check; the tag names the condition the weakened re-check stops
# deciding (the spec of the planted fault the case lets through, rust/custodes-check/tests/recheck_corpus.rs).
RECHECK_HAND: list[Tag] = [
    (RS, "unique_solve: A x = b unchecked", "Q.unique_solve", ["solves"]),
    (RS, "inverse: A B = 1 unchecked", "Q.inverse", ["product_identity"]),
    (RS, "det: L U = P A unchecked", "Q.det", ["lu_product"]),
    (RS, "det: swaps ignored", "Q.det", ["lu_product"]),
    (RS, "posdef: pivot sign unchecked", "Q.posdef", ["pivots_positive"]),
    (RS, "nullity: P N = 1 unchecked", "Q.nullity", ["n_independent"]),
    (RS, "singular: A x = 0 unchecked", "Q.singular", ["kernel_vector"]),
    (RS, "unitary: A Ah = 1 unchecked", "QI.unitary", ["rows_orthogonal", "rows_unit_norm"]),
    (RS, "posdef_qi: imaginary pivots allowed", "QI.posdef", ["pivots_positive"]),
    (RS, "spin: L = image of M unchecked", "QI.spin", ["lambda_from_m"]),
    (RS, "spin: orthochronous unchecked", "QI.spin", ["orthochronous"]),
    (RS, "monoid: associativity unchecked", "Fin.monoid", ["associative"]),
    (RS, "lp_optimal: dual objective unchecked", "Q.lp_optimal", ["dual_value"]),
    (RS, "lp_optimal: primal feasibility unchecked", "Q.lp_optimal", ["x_feasible"]),
    (RS, "Farkas: yT A >= 0 unchecked", "Q.lp_infeasible", ["ya_nonneg"]),
    (RS, "lp_unbounded: c.r > 0 weakened to >= 0", "Q.lp_unbounded", ["ray_improving"]),
    (RS, "lp_iis: Farkas support unchecked", "Q.lp_iis", ["farkas_support"]),
    (RS, "lp_iis: deletion points unchecked", "Q.lp_iis", ["points_satisfy_kept"]),
    (RS, "games: pure deviations unchecked", "Q.game_pure_nash", ["no_profitable_deviation"]),
    (RS, "games: eps tolerance widened", "Q.game_eps_nash", ["no_deviation_beyond_eps"]),
    (RS, "dominated: strictness dropped", "Q.game_dominated", ["strictly_better_everywhere"]),
    (RS, "undominated: best response unchecked", "Q.game_undominated", ["best_response"]),
    (RS, "pareto: strict improvement dropped", "Q.game_pareto_dominated", ["strictly_better_one"]),
    (RS, "correlated: incentive constraints unchecked", "Q.game_correlated", ["incentive_constraints"]),
    (RS, "zero_sum: zero-sum unchecked", "Q.game_zero_sum_value", ["zero_sum"]),
    (RS, "interval_accept: deviations unchecked", "Q.game_interval_accept", ["deviations_bounded"]),
    (RS, "interval_reject: always a sure deviation", "Q.game_interval_reject", ["some_deviation_wins"]),
    (RS, "interval box: emptiness unchecked", "Q.game_interval_accept", ["box_ok"]),
    (RS, "interval_abstain: no-witness unchecked", "Q.game_interval_abstain", ["u_no_not_equilibrium"]),
    (RS, "coop_member: blocking unchecked", "Q.coop_core_member", ["no_blocking"]),
    (RS, "coop_empty: balance unchecked", "Q.coop_core_empty", ["balanced"]),
    (RS, "coop_empty: strict gap weakened", "Q.coop_core_empty", ["strict_gap"]),
    (RS, "coop_empty: weight sign unchecked", "Q.coop_core_empty", ["weights_nonneg"]),
    (RS, "moderation: consistency unchecked", "Q.mod_conditional", ["consistent"]),
    (RS, "moderation: triangle unchecked", "Q.mod_conditional", ["consistent"]),
    (RS, "moderation: lower bound unchecked", "Q.mod_conditional", ["lower_exact"]),
    (RS, "moderation: contrast verdict reversed", "Q.mod_contrast", ["verdict_matches"]),
    (RS, "condorcet: majority unchecked", "Q.vote_condorcet_winner", ["beats_every_other"]),
    (RS, "no_condorcet: defeater margin unchecked", "Q.vote_no_condorcet", ["defeater_beats_or_ties"]),
    (RS, "no_condorcet: missing defeater allowed", "Q.vote_no_condorcet", ["defeater_differs"]),
    (RS, "winner sets unchecked", "Q.vote_plurality", ["winner_set_exact"]),
    (RS, "borda: stated scores unchecked", "Q.vote_borda", ["scores_match"]),
    (RS, "margin: losses not subtracted", "Q.vote_condorcet_winner", ["beats_every_other"]),
    (RS, "manipulable: gain unchecked", "Q.vote_manipulable", ["misreport_gains"]),
    (RS, "not_manipulable: misreports not enumerated", "Q.vote_not_manipulable", ["no_misreport_gains"]),
    (RS, "manipulation: tie-break validity unchecked", "Q.vote_manipulable", ["tiebreak_ranking"]),
    (RS, "marginal: upper dual unchecked", "Q.marg_upper", ["dual_feasible"]),
    (RS, "marginal: joint against the tables unchecked", "Q.marg_upper", ["attain_matches_tables"]),
    (RS, "marg_nonidentified: distinct targets unchecked", "Q.marg_nonidentified", ["targets_differ"]),
    (RS, "marg_verdict: verdict unchecked", "Q.marg_verdict", ["verdict_matches"]),
    (RS, "marg_no_joint: y.q < 0 weakened", "Q.marg_no_joint", ["farkas_yq_negative"]),
    (RS, "rup: running out of hints accepted", "B.sat_unsat", ["rup_steps"]),
    (RS, "sat: empty clause not required", "B.sat_unsat", ["derives_empty"]),
    (RS, "arrow CNF: one IIA clause direction dropped", "B.arrow_base", ["rup_steps"]),
    (RS, "game_ess: replies not compared", "Q.game_ess", ["best_replies_listed"]),
    (RS, "game_ess: pivots unchecked", "Q.game_ess", ["pivots_positive"]),
    (RS, "game_ess: above the diagonal unread", "Q.game_ess", ["l_unit_lower"]),
    (RS, "game_not_ess: second condition unchecked", "Q.game_not_ess", ["y_refutes"]),
    (RS, "game_potential: only player 0 checked", "Q.game_potential", ["potential_exact"]),
    (RS, "game_potential: maximum unchecked", "Q.game_potential", ["p_maximizes"]),
    (RS, "game_no_potential: loop sum unchecked", "Q.game_no_potential", ["loop_sum_nonzero"]),
    (RS, "img_stack: scope unchecked", "Q.img_stack", ["scope_covered"]),
    (RS, "img_stack: factor unchecked", "Q.img_stack", ["factor_covers_kernel"]),
    (RS, "img_stack: bound unchecked", "Q.img_stack", ["bound_exact"]),
    (RS, "img_grid: cell start unchecked", "Q.img_grid", ["x_partition"]),
    (RS, "img_grid: level factor unchecked", "Q.img_grid", ["x_factor"]),
]

ENVELOPE_WHY = ("an envelope corruption (stale sha256, schema version, unknown or relabelled spec id): refused before "
                "any spec condition is read")


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def evaluator_tags(envelope: list[str], log: list[str]) -> list[Tag]:
    """Tags computed by tools/condition_eval.py; G5 envelope corruptions are collected in `envelope`."""
    out: list[Tag] = []
    for src in (F0, MG, AL, Z3):
        man = toml_loads((ROOT / src).read_text(encoding="utf-8"))
        for f in man["fault"]:
            if f.get("kind", "cert") != "cert" or "file" not in f:
                continue
            p = (ROOT / src).parent / str(f["file"])
            try:
                raw = _load_json(p)
            except (OSError, ValueError):
                continue
            if not isinstance(raw, dict):
                continue
            cert = cast(dict[str, Any], raw)
            if cert.get("spec_id") not in EVAL_SPECS:
                continue
            if "schema" in f.get("refused_by", []):
                continue
            try:
                b = broken(cert)
            except Exception as e:  # noqa: BLE001  (a fault the evaluator cannot read is reported, not tagged)
                log.append(f"eval failed {src} {f['id']} {e}")
                continue
            out.append((src, str(f["id"]), str(cert["spec_id"]), sorted(b)))
    from gates import g5_certs
    examples = sorted((ROOT / "python" / "examples").glob("*.json"))
    for p in examples:
        cert = _load_json(p)
        for lbl, m in g5_certs.value_mutations(cert):
            out.append(("gates/g5_certs.py", f"{p.stem}/{lbl}", str(cert["spec_id"]), sorted(broken(m))))
    for p in examples:
        cert = _load_json(p)
        for lbl, _m in g5_certs.structural_mutations(cert):
            if lbl in ("non-canonical-rational", "float"):
                out.append(("gates/g5_certs.py", f"{p.stem}/{lbl}", str(cert["spec_id"]), ["form.exact_rationals"]))
            elif lbl == "dropped-row":
                out.append(("gates/g5_certs.py", f"{p.stem}/{lbl}", str(cert["spec_id"]), ["form.shapes"]))
            else:
                envelope.append(f"{p.stem}/{lbl}")
    import check_marginal as cm
    for name, how, _want in cm.PLANTED:
        cert = _load_json(ROOT / "python" / "corpus" / "marginal" / f"{name}.json")
        out.append(("python/check_marginal.py", f"{name}/{how}", str(cert["spec_id"]),
                    sorted(broken(cm.corrupt(cert, how)))))
    return out


def q(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def build(log: list[str]) -> str:
    """The text of conditions.toml; faults whose tag breaks nothing are reported in `log`."""
    lines = ["# Conditions each spec checks, declared by name, and the conditions every planted fault breaks.",
             "# Format: v0.1.9 step 0 (s0_conditions_format.md). Reader: tools/fault_conditions.py. Tags of faults on the",
             "# F0, F1 linear-program and F1-marg specs are verified by tools/condition_eval.py (tools/f0_faults.py runs it).",
             "# Generated by tools/build_conditions.py; do not edit by hand (--check confirms the file is current).", ""]
    for sid in sorted(DECL):
        lines += ["[[spec]]", f"spec_id = {q(sid)}", ""]
        for name, kind, stmt, imp in DECL[sid]:
            lines += ["[[spec.condition]]", f"name = {q(name)}", f"kind = {q(kind)}", f"statement = {q(stmt)}"]
            if imp:
                lines.append("implied_by = [" + ", ".join(q(x) for x in imp) + "]")
            lines.append("")
    envelope: list[str] = []
    tags: list[tuple[str, str, str, list[str], str | None]] = [(s, f, sp, b, None) for s, f, sp, b in HAND + RECHECK_HAND]
    tags += [(s, f, sp, b, "evaluated by tools/condition_eval.py") for s, f, sp, b in evaluator_tags(envelope, log)]
    seen: set[tuple[str, str]] = set()
    for s, f, sp, b, note in tags:
        if (s, f) in seen:
            continue
        seen.add((s, f))
        if not b:
            log.append(f"BREAKS NOTHING: {s} {f} {sp}")
            continue
        lines += ["[[tag]]", f"source = {q(s)}", f"fault = {q(f)}", f"spec_id = {q(sp)}",
                  "breaks = [" + ", ".join(q(x) for x in b) + "]"]
        if f.startswith("value check added"):
            lines.append(f"note = {q(NOTES['value check added'])}")
        elif note and not f.endswith(("/float", "/non-canonical-rational", "/dropped-row")):
            lines.append(f"note = {q(note)}")
        lines.append("")
    for s, f, why in OUT_OF_SCOPE:
        lines += ["[[tag]]", f"source = {q(s)}", f"fault = {q(f)}", 'spec_id = ""', f"out_of_scope = {q(why)}", ""]
    for f in envelope:
        lines += ["[[tag]]", f"source = {q('gates/g5_certs.py')}", f"fault = {q(f)}", 'spec_id = ""',
                  f"out_of_scope = {q(ENVELOPE_WHY)}", ""]
    for d, why in LOOSE.items():
        for x in sorted((ROOT / d).iterdir()):
            if x.is_file():
                lines += ["[[tag]]", f"source = {q(d)}", f"fault = {q(x.stem)}", 'spec_id = ""',
                          f"out_of_scope = {q(why)}", ""]
    log.append(f"tags {len(seen)}")
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--check", action="store_true", help="exit 1 when the committed file differs from a fresh build")
    ap.add_argument("--out", type=Path, default=OUT, help="the file to write or check (default: %(default)s)")
    a = ap.parse_args(argv)
    log: list[str] = []
    text = build(log)
    for line in log:
        print(line)
    if a.check:
        cur = a.out.read_text(encoding="utf-8") if a.out.is_file() else ""
        if cur != text:
            print(f"build_conditions: {a.out} is stale; run tools/build_conditions.py")
            return 1
        print(f"build_conditions: {a.out} is current")
        return 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"build_conditions: wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
