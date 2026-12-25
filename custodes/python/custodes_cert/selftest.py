"""Full-system A/B self-test of an installed Custodiet Scientiam.

Run it right after installing (pip cannot run code during the install itself):

    pip install custodiet-scientiam && custodiet selftest
    python -m custodes_cert.selftest            # the same, without the Rust launcher

What it does, and reports in plain English (custodiet-selftest-report.md, bottom line first):

1. Install checks: the `custodiet` command runs, the `custodes` alias exists, the Python package imports.
2. A side: the known-correct example certificates shipped inside this package (selftest_certs/).
   B side: corrupted copies of each of them in seven families (integrity, numeric, type, encoding, shape,
   schema, semantic). Every B except the naive tamper has its sha256 recomputed, so the fingerprint cannot
   be what catches it.
3. Every certificate goes through every layer available:
     validate  envelope, sha256, then the data against its spec (keys, encodings, shapes, triangularity)
     recheck   independent exact re-check in Rust of every certificate kind (advisory: only the kernel decides)
     check     the Lean kernel; runs automatically when a checkout with its Lean project built is found
               (--root, $CUSTODES_ROOT, or upwards from the current directory), or else the Lean that
               `custodiet setup lean` installed (v0.1.8.2); otherwise it is skipped and the report says why.
               --kernel forces it (exit 2 naming what is missing), --no-kernel skips it.
4. Every outcome is compared with what the system is designed to do. Anything that is not is listed
   with WHERE (layer, certificate, corruption) and WHY (the tool's own message).

Exit 0: everything behaved as designed. Exit 1: something did not (see the report). Exit 2: setup error.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any, TypedDict, TypeGuard

# A certificate and its parts as parsed JSON: json.loads returns Any (the stdlib boundary), and the
# corruptions below deliberately break every shape, so nothing narrower holds for them.
Cert = dict[str, Any]
Path_ = tuple[int, ...]   # index path to a leaf inside a nested list


class LayerOut(TypedDict):
    exit: int
    msg: str


class Result(TypedDict):
    cert: str
    spec_id: str
    family: str
    label: str
    should_accept: bool
    why_true: str | None
    layers: dict[str, LayerOut]   # written flat into the results JSON (see _flat)


class EnvRow(TypedDict):
    check: str
    ok: bool
    detail: str


class _ProblemBase(TypedDict):
    where: str
    cert: str
    label: str
    expected: str
    got: str
    why: str


class Problem(_ProblemBase, total=False):
    family: str


class LayerStats(TypedDict):
    false_accepts: int
    false_rejects: int
    no_verdict: int
    caught: int


class KernelInfo(TypedDict):
    ran: bool
    why: str


class Summary(TypedDict):
    certificates: int
    should_accept: int
    should_refuse: int
    layers: dict[str, LayerStats]
    bottom_line: str
    passed: bool
    kernel: KernelInfo
    seconds: float


def _is_list(v: object) -> TypeGuard[list[Any]]:
    return isinstance(v, list)


def _is_obj(v: object) -> TypeGuard[dict[Any, Any]]:
    return isinstance(v, dict)

CERTS = Path(__file__).resolve().parent / "selftest_certs"
N_BUNDLED = 53   # 11 linear-algebra and monoid certificates, one of each linear-programming kind and one of
                 # each finite-game kind (v0.1.6: 14 kinds); v0.1.8.1: one of each coalition (2), moderation (2),
                 # collective-decision (7), minimal-infeasibility (1), marginal-problem (5) and Boolean (2:
                 # B.sat_unsat, the pigeonhole 4 into 3 refutation; B.arrow_base, Arrow for 2 voters and 3
                 # alternatives) kind; v0.1.9: one of each kind of evolutionary stability (2), exact potentials (2)
                 # and imaging (2)
LAYERS = ("validate", "recheck", "check")
FAMS = ["integrity", "numeric", "type", "encoding", "shape", "schema", "semantic"]
FAM_DESC = {
    "integrity": "a value changed, fingerprint left stale (naive tamper)",
    "numeric": "a number changed: +1, sign flip, halved",
    "type": "a value's JSON type changed: number, float string, null, bool, nested list",
    "encoding": "non-canonical rational text: 2/4, -0, +1, 1/0, 01, padded, 1/-2",
    "shape": "rows or columns dropped or added, ragged, emptied, transposed",
    "schema": "schema version, field, unknown spec, missing or extra key, no fingerprint",
    "semantic": "well-formed but different claim: rows swapped, fields swapped, spec relabelled",
}


# ---------------------------------------------------------------- corruptions

def _canonical(o: object) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _rehash(c: Cert) -> Cert:
    core = {k: c[k] for k in ("schema", "spec_id", "field", "data") if k in c}
    c["sha256"] = hashlib.sha256(_canonical(core).encode()).hexdigest()
    return c


def _enc(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _leaves(v: object, path: Path_ = ()) -> Iterator[Path_]:
    if _is_list(v):
        for i, x in enumerate(v):
            yield from _leaves(x, path + (i,))
    elif isinstance(v, (str, int)) and not isinstance(v, bool):
        yield path


def _get(v: Any, p: Path_) -> Any:
    for i in p:
        v = v[i]
    return v


def _put(v: Any, p: Path_, x: object) -> None:
    for i in p[:-1]:
        v = v[i]
    v[p[-1]] = x


def _num(x: str | int) -> Fraction:
    return Fraction(x) if isinstance(x, str) else Fraction(int(x))


VERDICTS = ("accept", "reject", "abstain")
IMG_VERDICTS = ("pass", "fail", "abstain")     # of the kinds Q.img_
# (spec id prefix, corruption label prefix): shape or schema changes the decoder leaves to the kernel (see variants).
LEFT_TO_KERNEL = (("Q.vote_", "ballots: drop last row"), ("Q.vote_", "ballots: drop last column"),
                  ("Q.vote_", "ballots: extra row"), ("Q.vote_", "ballots: ragged"), ("Q.vote_", "winners: vector"),
                  ("Q.vote_", "tiebreak: vector"), ("Q.vote_", "misreport: vector"),
                  ("Q.vote_", "defeaters: drop last row"), ("Q.vote_borda", "missing data key 'scores'"),
                  ("Q.coop_core_empty", "lambda: drop last row"), ("Q.marg_", "vars: vector lengthened"),
                  # F3b (s18c): the B decoders check form only (step 14). A clause dropped, added or shortened is
                  # another CNF in the same form, and a proof without its last step is another proof; whether
                  # the CNF is refuted and the empty clause derived is the kernel's (Rup.check).
                  ("B.", "cnf: drop last row"), ("B.", "cnf: drop last column"), ("B.", "cnf: extra row"),
                  ("B.", "cnf: ragged"), ("B.", "lrat: drop last row"),
                  # a stage may list any number of weights, none included: fewer weights are another chain
                  ("Q.img_stack", "kernel: drop last column"), ("Q.img_stack", "kernel: ragged"))


def _is_q(x: object) -> bool:
    """A leaf the numeric corruptions can read: an int or a rational string."""
    if isinstance(x, int):
        return not isinstance(x, bool)
    try:
        Fraction(str(x))
    except (ValueError, ZeroDivisionError):
        return False
    return True


def _back(orig: object, f: Fraction) -> str | int:
    return _enc(f) if isinstance(orig, str) else int(f)


def variants(cert: Cert) -> list[tuple[str, str, Cert]]:
    """(family, label, corrupted certificate) triples. All but 'integrity' and the missing-sha256 case are rehashed."""
    data = cert["data"]
    keys = list(data)
    out: list[tuple[str, str, Cert]] = []

    def mk(fam: str, label: str, fn: Callable[[Cert], object], rehashed: bool = True) -> None:
        c = copy.deepcopy(cert)
        try:
            fn(c)
        except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
            return
        if rehashed:
            _rehash(c)
        # `swaps` (Q.det) is an optional list of row swaps: changing it, or dropping it, leaves a well-formed
        # certificate with a different row order. That is a change of claim (semantic), not of form.
        if fam in ("shape", "schema") and (label.startswith("swaps") or "'swaps'" in label):
            fam = "semantic"
        # Q.lp_infeasible has no vector of length n (only y, of length m), so dropping a column of A leaves a
        # well-formed certificate for a different program: a change of claim, not of form.
        if fam == "shape" and cert["spec_id"] == "Q.lp_infeasible" and label == "A: drop last column":
            fam = "semantic"
        # The v0.1.8.1 decoders refuse only what the kernel cannot see (the form/value line of step 9): a
        # ballot's length, a winner set, a tie-break order or a misreport that is not a ranking, a defeater
        # list missing an entry, a sparse weight list with one weight fewer, an added variable no scope reads
        # are values the kernel decides (validB, the exact winner set, the checkers). Such a change leaves a
        # well-formed certificate for a different claim: semantic, refused by the kernel.
        if fam in ("shape", "schema") and any(cert["spec_id"].startswith(s) and label.startswith(p)
                                              for s, p in LEFT_TO_KERNEL):
            fam = "semantic"
        if _canonical(c) != _canonical(cert):
            out.append((fam, label, c))

    def setleaf(c: Cert, k: str, p: Path_, f: Callable[[Any], object]) -> None:
        if p == ():
            c["data"][k] = f(c["data"][k])
        else:
            _put(c["data"][k], p, f(_get(c["data"][k], p)))

    def leaf(k: str, p: Path_, f: Callable[[Any], object]) -> Callable[[Cert], object]:
        return lambda c: setleaf(c, k, p, f)

    def bind(k: str, g: Callable[[Cert, str], object]) -> Callable[[Cert], object]:
        return lambda c: g(c, k)

    def setkey(k: str, val: object) -> Callable[[Cert], object]:
        return lambda c: c["data"].__setitem__(k, val)

    k0 = keys[0]
    p0 = next(_leaves(data[k0]), ())
    mk("integrity", f"{k0} +1, sha256 not recomputed",
       lambda c: setleaf(c, k0, p0, lambda x: _back(x, _num(x) + 1)), rehashed=False)

    for k in keys:
        v = data[k]
        ps: list[Path_]
        if _is_list(v):
            ps = list(_leaves(v))
        elif isinstance(v, (str, int)) and not isinstance(v, bool):
            ps = [()]
        else:
            ps = []
        # Only numbers are bumped: a word leaf (a verdict, a rule name, "inf") is not a rational. A changed
        # verdict is a different claim in the same form (semantic).
        ps = [p for p in ps if _is_q(_get(v, p))]
        words = IMG_VERDICTS if cert["spec_id"].startswith("Q.img_") else VERDICTS
        if k == "verdict" and v in words:
            for w in words:
                if w != v:
                    mk("semantic", f"verdict {v} changed to {w}", setkey("verdict", w))
        if not ps:
            continue
        first, last = ps[0], ps[-1]
        for p, where in ((first, "first"), (last, "last")):
            mk("numeric", f"{k} {where} entry +1", leaf(k, p, lambda x: _back(x, _num(x) + 1)))
        nz = next((p for p in ps if _num(_get(v, p)) != 0), None)   # _get(v, ()) is v itself
        if nz is not None:
            mk("numeric", f"{k} sign flip of a nonzero entry", leaf(k, nz, lambda x: _back(x, -_num(x))))
            if isinstance(_get(v, nz) if nz else v, str):
                mk("numeric", f"{k} nonzero entry halved", leaf(k, nz, lambda x: _back(x, _num(x) / 2)))
        if isinstance(_get(v, first) if first else v, str):
            types: list[tuple[str, Callable[[Any], object]]] = [("JSON number instead of string", lambda x: float(_num(x)) if _num(x).denominator > 1 else int(_num(x))),
                           ("float string '0.5'", lambda x: "0.5"), ("null", lambda x: None),
                           ("bool true", lambda x: True), ("nested list", lambda x: [x])]
            for lab, f in types:
                mk("type", f"{k}: {lab}", leaf(k, first, f))
            encs: list[tuple[str, Callable[[Any], object]]] = [("non-lowest-terms '2/4'", lambda x: "2/4"), ("'-0'", lambda x: "-0"), ("'+1'", lambda x: "+1"),
                           ("division by zero '1/0'", lambda x: "1/0"), ("leading zero '01'", lambda x: "01"),
                           ("padded ' 1'", lambda x: " 1"), ("negative denominator '1/-2'", lambda x: "1/-2")]
            for lab, f in encs:
                mk("encoding", f"{k}: {lab}", leaf(k, first, f))
        if _is_list(v) and v and _is_list(v[0]):
            mk("shape", f"{k}: drop last row", bind(k, lambda c, k: c["data"][k].pop()))
            mk("shape", f"{k}: drop last column", bind(k, lambda c, k: [r.pop() for r in c["data"][k]]))
            mk("shape", f"{k}: extra row", bind(k, lambda c, k: c["data"][k].append(copy.deepcopy(c["data"][k][-1]))))
            mk("shape", f"{k}: ragged (one row shortened)", bind(k, lambda c, k: c["data"][k][0].pop()))
            mk("shape", f"{k}: empty", bind(k, lambda c, k: c["data"][k].clear()))
            if len(v) > 1 and all(_is_list(r) and len(r) == len(v) for r in v):
                mk("shape", f"{k}: transposed", bind(k, lambda c, k: c["data"].__setitem__(k, [list(r) for r in zip(*c["data"][k])])))
                mk("semantic", f"{k}: two rows swapped", bind(k, lambda c, k: c["data"][k].__setitem__(slice(0, 2), [c["data"][k][1], c["data"][k][0]])))
        elif _is_list(v) and v:
            mk("shape", f"{k}: vector shortened", bind(k, lambda c, k: c["data"][k].pop()))
            mk("shape", f"{k}: vector lengthened", bind(k, lambda c, k: c["data"][k].append(copy.deepcopy(c["data"][k][-1]))))
            mk("shape", f"{k}: vector emptied", bind(k, lambda c, k: c["data"][k].clear()))

    mk("schema", "schema 'custodes.cert/2'", lambda c: c.__setitem__("schema", "custodes.cert/2"))
    mk("schema", "field changed", lambda c: c.__setitem__("field", {"Q": "QI", "QI": "Q", "Fin": "Q", "B": "Q"}[c["field"]]))
    mk("schema", "unknown spec_id", lambda c: c.__setitem__("spec_id", c["spec_id"] + "_x"))
    mk("schema", f"missing data key '{keys[-1]}'", lambda c: c["data"].pop(keys[-1]))
    mk("schema", "extra data key 'z'", lambda c: c["data"].__setitem__("z", "1"))
    mk("schema", "missing 'sha256' key", lambda c: c.pop("sha256"), rehashed=False)
    other = {"Q.det": "Q.singular", "Q.singular": "Q.det", "Q.inverse": "Q.unique_solve", "Q.unique_solve": "Q.inverse",
             "Q.posdef": "Q.det", "QI.posdef": "QI.unitary", "QI.unitary": "QI.posdef", "Q.nullity": "Q.singular",
             "QI.spin": "QI.unitary", "Fin.monoid": "Q.det",
             "Q.lp_optimal": "Q.lp_unbounded", "Q.lp_unbounded": "Q.lp_optimal",
             "Q.lp_infeasible": "Q.singular",
             "Q.game_pure_nash": "Q.game_pareto_efficient", "Q.game_pareto_efficient": "Q.game_pure_nash",
             "Q.game_correlated": "Q.game_not_correlated", "Q.game_not_correlated": "Q.game_correlated",
             "Q.game_interval_accept": "Q.game_interval_reject", "Q.game_interval_reject": "Q.game_interval_accept",
             "Q.game_ess": "Q.game_not_ess", "Q.game_not_ess": "Q.game_ess",
             "Q.game_potential": "Q.game_no_potential", "Q.game_no_potential": "Q.game_potential",
             # v0.1.8.1 families (step 18). A pair whose data keys differ is still a change of claim: the
             # relabelled certificate must be refused, by the decoder or by the kernel.
             "Q.coop_core_member": "Q.coop_core_empty", "Q.coop_core_empty": "Q.coop_core_member",
             "Q.mod_conditional": "Q.mod_contrast", "Q.mod_contrast": "Q.mod_conditional",
             "Q.vote_condorcet_winner": "Q.vote_no_condorcet", "Q.vote_no_condorcet": "Q.vote_condorcet_winner",
             "Q.vote_plurality": "Q.vote_copeland", "Q.vote_copeland": "Q.vote_plurality",
             "Q.vote_borda": "Q.vote_plurality",
             "Q.vote_manipulable": "Q.vote_not_manipulable", "Q.vote_not_manipulable": "Q.vote_manipulable",
             "Q.lp_iis": "Q.lp_infeasible",
             "Q.marg_upper": "Q.marg_lower", "Q.marg_lower": "Q.marg_upper", "Q.marg_verdict": "Q.marg_upper",
             "Q.marg_nonidentified": "Q.marg_no_joint", "Q.marg_no_joint": "Q.marg_nonidentified",
             # F3b (step 18, s18c): the two Boolean kinds carry different data keys, so a relabel is refused
             "B.sat_unsat": "B.arrow_base", "B.arrow_base": "B.sat_unsat",
             # imaging: other data keys as well
             "Q.img_stack": "Q.img_grid", "Q.img_grid": "Q.img_stack",
             }.get(cert["spec_id"])
    if other:
        mk("semantic", f"spec_id relabelled to {other}", lambda c: c.__setitem__("spec_id", other))
    mats = [k for k in keys if isinstance(data[k], list) and data[k] and isinstance(data[k][0], list)]
    if len(mats) >= 2 and len(data[mats[0]]) == len(data[mats[1]]):
        a, b = mats[0], mats[1]
        mk("semantic", f"'{a}' and '{b}' swapped", lambda c: c["data"].update({a: c["data"][b], b: c["data"][a]}))
    # Finite games: two corruptions that keep the certificate well formed but change the game.
    tables = [k for k in ("u", "lo", "hi", "u_yes", "u_no") if k in data]
    sv = data.get("s")
    if tables and _is_list(sv) and len(sv) == 2 and all(isinstance(k, int) for k in sv):
        m, n = int(sv[0]), int(sv[1])

        def swap_players(c: Cert) -> None:
            for k in tables:
                c["data"][k] = [c["data"][k][1], c["data"][k][0]]

        def transpose(c: Cert) -> None:
            # the table of profile (r, col) moves to (col, r): s becomes [n, m], and each player's flat
            # table is reshaped m x n, transposed, and flattened again
            for k in tables:
                c["data"][k] = [[row[r * n + col] for col in range(n) for r in range(m)] for row in c["data"][k]]
            c["data"]["s"] = [n, m]

        mk("semantic", "players' payoff tables swapped", swap_players)
        mk("semantic", "payoff matrix transposed", transpose)
    return out


# Corruptions that still state a TRUE, well-formed claim. Established by the Lean kernel (it accepts them) and
# read by hand; see the report. They count as "should accept". Each entry: (certificate, label prefix, why).
_STILL_TRUE_ALL: list[tuple[str, str, str | None]] = [
    ("inverse", "'A' and 'B' swapped", "B = A^-1 implies A = B^-1, so the swapped claim is also true"),
    ("singular", "A: two rows swapped", "a row swap keeps A singular and x in its kernel"),
    ("unitary", "A: two rows swapped", "a row permutation of a unitary matrix is unitary"),
    ("posdef", "A: two rows swapped", None),  # placeholder, never matches a true claim (kept out below)
    # Linear-programming witnesses are robust: a small change to the program often leaves the same witness
    # valid, so the corrupted certificate states a different claim that is also true. Each entry below was
    # accepted by the Lean kernel (whose soundness theorem then proves it) and re-decided TRUE by
    # python/check_lp.py and by Z3 (tools/independent/z3_certs.py --cert), 2026-12-15.
    # lp_infeasible: A = [[1,-1],[-1,1]], b = (-2,1), y = (1/2,1/2): y^T A = 0, b.y = -1/2.
    ("lp_infeasible", "A first entry +1", "y^T A = (1/2, 0) >= 0 and b.y = -1/2 < 0: y still refutes the system"),
    ("lp_infeasible", "A last entry +1", "y^T A = (0, 1/2) >= 0 and b.y = -1/2 < 0: y still refutes the system"),
    ("lp_infeasible", "A: drop last column", "x <= -2 and -x <= 1 has no x >= 0, refuted by the same y"),
    ("lp_infeasible", "A: two rows swapped", "y has equal entries, so y^T A = 0 still and b.y = -1/2: still infeasible"),
    # lp_unbounded: A = [[1,-1],[1,-2]], b = (1,0), c = (1,1), x = (2,1), r = (1,1): A r = (0,-1), c.r = 2.
    ("lp_unbounded", "A sign flip of a nonzero entry", "A r = (-2,-1) <= 0, x still feasible, c.r = 2 > 0: still unbounded"),
    ("lp_unbounded", "A nonzero entry halved", "A r = (-1/2,-1) <= 0, x still feasible, c.r = 2 > 0: still unbounded"),
    ("lp_unbounded", "b first entry +1", "raising b only enlarges the feasible set: x stays feasible, r stays a ray"),
    ("lp_unbounded", "b last entry +1", "raising b only enlarges the feasible set: x stays feasible, r stays a ray"),
    ("lp_unbounded", "c first entry +1", "c.r = 3 > 0 with x and r unchanged: still unbounded"),
    ("lp_unbounded", "c last entry +1", "c.r = 3 > 0 with x and r unchanged: still unbounded"),
    ("lp_unbounded", "c nonzero entry halved", "c.r = 3/2 > 0 with x and r unchanged: still unbounded"),
    ("lp_unbounded", "x last entry +1", "x = (2,2) is also feasible (A x = (0,-2) <= b): any feasible start works"),
    ("lp_unbounded", "x nonzero entry halved", "x = (1,1) is also feasible (A x = (0,-1) <= b): any feasible start works"),
    ("lp_unbounded", "r last entry +1", "r = (1,2): A r = (-1,-3) <= 0 and c.r = 3 > 0, another improving ray"),
    ("lp_unbounded", "r nonzero entry halved", "r = (1/2,1): A r = (-1/2,-3/2) <= 0 and c.r = 3/2 > 0, another improving ray"),
    # Finite games. A game claim reads only some payoffs (an equilibrium reads the payoffs at the profile and at
    # its unilateral deviations; dominance reads one player's table), and it survives any change that keeps the
    # relevant comparisons' signs. Each entry was accepted by the Lean kernel and re-decided TRUE by
    # python/check_games.py (PASS=60 FAIL=0) and by Z3 (33/33 CONFIRMED), 2026-12-15.
    # The prisoner's dilemma tables (C = 0, D = 1, profile index 2 a0 + a1): u0 = (3,0,5,1), u1 = (3,5,0,1).
    ("game_pure_nash", "u first entry +1", "u0(C,C) is neither the payoff at (D,D) nor at a unilateral deviation from it"),
    ("game_pure_nash", "u nonzero entry halved", "u0(C,C) is neither the payoff at (D,D) nor at a unilateral deviation from it"),
    ("game_pure_nash", "u sign flip of a nonzero entry", "u0(C,C) is neither the payoff at (D,D) nor at a unilateral deviation from it"),
    ("game_pure_nash", "u last entry +1", "u1(D,D) = 2 > u1(D,C) = 0: raising a payoff at the equilibrium keeps it one"),
    ("game_pareto_efficient", "u first entry +1", "(C,C) = (4,3): every other outcome is worse for some player"),
    ("game_pareto_efficient", "u nonzero entry halved", "(C,C) = (3/2,3): (D,D) = (1,1), (D,C) = (5,0), (C,D) = (0,5) each lose for someone"),
    ("game_pareto_efficient", "u last entry +1", "(D,D) = (1,2) is still worse than (C,C) = (3,3) for both"),
    ("game_pareto_efficient", "p first entry +1", "(D,C) = (5,0): no outcome gives player 0 as much, so none dominates it"),
    ("game_pareto_efficient", "p last entry +1", "(C,D) = (0,5): no outcome gives player 1 as much, so none dominates it"),
    ("game_pareto_dominated", "u first entry +1", "(C,C) = (4,3) still beats (D,D) = (1,1) for both"),
    ("game_pareto_dominated", "u nonzero entry halved", "(C,C) = (3/2,3) still beats (D,D) = (1,1) for both"),
    ("game_pareto_dominated", "u last entry +1", "(C,C) = (3,3) still beats (D,D) = (1,2) for both"),
    ("game_dominated", "i ", "player 1's table is the mirror image: D beats C for player 1 too (5 > 3, 1 > 0)"),
    ("game_dominated", "u first entry +1", "D still beats C for player 0: 5 > 4 and 1 > 0"),
    ("game_dominated", "u nonzero entry halved", "D beats C for player 0 by more: 5 > 3/2 and 1 > 0"),
    ("game_dominated", "u sign flip of a nonzero entry", "D beats C for player 0 by more: 5 > -3 and 1 > 0"),
    ("game_dominated", "u last entry +1", "u1 does not enter player 0's dominance"),
    ("game_undominated", "i ", "the mirror image: against the belief 'player 0 cooperates', D is player 1's best reply (5 > 3)"),
    ("game_undominated", "u first entry +1", "against C, D still earns 5 > 4, so D is a best reply to the belief"),
    ("game_undominated", "u nonzero entry halved", "against C, D still earns 5 > 3/2, so D is a best reply to the belief"),
    ("game_undominated", "u sign flip of a nonzero entry", "against C, D still earns 5 > -3, so D is a best reply to the belief"),
    ("game_undominated", "u last entry +1", "u1 does not enter player 0's dominance"),
    # Matching pennies, u0 = (1,-1,-1,1), u1 = (-1,1,1,-1): the cycle of profitable deviations depends only on signs.
    ("game_no_pure_nash", "u first entry +1", "u0(H,H) = 2: every payoff comparison keeps its sign, so every profile keeps a deviation"),
    ("game_no_pure_nash", "u nonzero entry halved", "u0(H,H) = 1/2: every payoff comparison keeps its sign"),
    ("game_no_pure_nash", "u last entry +1", "u1(T,T) = 0 < u1(T,H) = 1: player 1 still deviates at (T,T)"),
    # Rock, paper, scissors with both at (1/2,1/4,1/4), eps = 1/4 (the least epsilon).
    ("game_eps_nash", "eps first entry +1", "eps = 5/4 >= 1/4: a larger epsilon is a weaker claim"),
    ("game_eps_nash", "eps last entry +1", "eps = 5/4 >= 1/4: a larger epsilon is a weaker claim"),
    ("game_eps_nash", "u first entry +1", "the least epsilon of the changed game is still exactly 1/4"),
    ("game_eps_nash", "u last entry +1", "the least epsilon of the changed game is still exactly 1/4"),
    ("game_eps_nash", "u nonzero entry halved", "the least epsilon of the changed game is still exactly 1/4"),
    ("game_eps_nash", "u sign flip of a nonzero entry", "the least epsilon of the changed game is still exactly 1/4"),
    # Added 2026-12-16 with the swap and transpose corruptions and the six F2 kinds of that day. Each entry was
    # accepted by the Lean kernel and re-decided TRUE by Z3 (tools/independent/z3_certs.py --cert, 34/34 CONFIRMED).
    # In a symmetric two-player game (u1(a,b) = u0(b,a): the prisoner's dilemma, chicken, rock-paper-scissors,
    # matching pennies up to sign) swapping the players' tables and transposing the matrix give the SAME
    # certificate: the game with the roles exchanged, which is the original game or its mirror image.
    ("game_eps_nash", "players' payoff tables swapped", "rock-paper-scissors with the cycle reversed: against (1/2,1/4,1/4) the pure payoffs are (0,-1/4,1/4), best gain still 1/4"),
    ("game_eps_nash", "payoff matrix transposed", "the same certificate as the swap (symmetric game): best gain still exactly 1/4"),
    ("game_mixed_nash", "players' payoff tables swapped", "matching pennies with the roles exchanged: against (1/2,1/2) every pure strategy pays 0, so no deviation gains"),
    ("game_no_pure_nash", "players' payoff tables swapped", "matching pennies with the roles exchanged: the best-reply cycle runs the other way, every profile still has a deviation"),
    ("game_pareto_efficient", "players' payoff tables swapped", "the diagonal outcomes keep their vectors: (C,C) = (3,3); (C,D) = (5,0), (D,C) = (0,5), (D,D) = (1,1) each lose for someone"),
    ("game_pareto_efficient", "payoff matrix transposed", "the same certificate as the swap (symmetric game)"),
    ("game_pareto_dominated", "players' payoff tables swapped", "the diagonal outcomes keep their vectors: (C,C) = (3,3) still beats (D,D) = (1,1) for both"),
    ("game_pareto_dominated", "payoff matrix transposed", "the same certificate as the swap (symmetric game)"),
    # Chicken (Aumann), dare = 0, chicken = 1: u0 = (0,7,2,6), u1 = (0,2,7,6).
    # game_correlated: pi = (0,1/3,1/3,1/3). Its incentive gains are -1/3, 0, -1/3, 0 before any change.
    ("game_correlated", "u first entry +1", "u0(dare,dare) = 1: told chicken, player 0's gain from daring is ((1-2) + (7-6))/3 = 0, not positive"),
    ("game_correlated", "u last entry +1", "u1(chicken,chicken) = 7 only raises the payoff of obeying 'chicken': every gain stays <= 0"),
    # game_not_correlated: pi = (1/2,0,0,1/2), the coin flip between (dare,dare) and (chicken,chicken).
    ("game_not_correlated", "u first entry +1", "told chicken, player 0 still gains (7 - 6)/2 by daring; that comparison does not read u0(dare,dare)"),
    ("game_not_correlated", "u last entry +1", "u1 is changed, player 0's profitable deviation (7 - 6)/2 is untouched"),
    ("game_not_correlated", "u sign flip of a nonzero entry", "u0(dare,chicken) = -7, but told dare, player 0 now gains (2 - 0)/2 by switching to chicken"),
    ("game_not_correlated", "u nonzero entry halved", "u0(dare,chicken) = 7/2, but told dare, player 0 gains (2 - 0)/2 by switching to chicken"),
    ("game_not_correlated", "pi first entry +1", "pi sums to 2: not a distribution, so not a correlated equilibrium"),
    ("game_not_correlated", "pi last entry +1", "pi sums to 2: not a distribution, so not a correlated equilibrium"),
    ("game_not_correlated", "pi sign flip of a nonzero entry", "pi has a negative entry: not a distribution, so not a correlated equilibrium"),
    ("game_not_correlated", "pi nonzero entry halved", "pi sums to 3/4: not a distribution, so not a correlated equilibrium"),
    ("game_not_correlated", "players' payoff tables swapped", "chicken with the roles exchanged and pi symmetric: told dare, player 0 gains (7 - 0)/2 by switching"),
    ("game_not_correlated", "payoff matrix transposed", "the same certificate as the swap (symmetric game)"),
    # Interval prisoner's dilemmas (C = 0, D = 1). The abstain and accept boxes: temptation in [2,4], the rest fixed.
    # Lowering a lo entry or raising a hi entry only widens a box.
    ("game_interval_abstain", "lo sign flip of a nonzero entry", "lo0(C,C) = -3 widens the box: u_yes and u_no still lie in it, one with (C,C) an equilibrium, one without"),
    ("game_interval_abstain", "lo nonzero entry halved", "lo0(C,C) = 3/2 widens the box: u_yes and u_no still lie in it"),
    ("game_interval_abstain", "hi first entry +1", "hi0(C,C) = 4 widens the box: u_yes and u_no still lie in it"),
    ("game_interval_abstain", "hi last entry +1", "hi1(D,D) = 2 widens the box: u_yes and u_no still lie in it"),
    ("game_interval_accept", "lo sign flip of a nonzero entry", "(D,D) reads only (D,D), (C,D) and (D,C); lo0(C,C) is none of them"),
    ("game_interval_accept", "lo nonzero entry halved", "(D,D) reads only (D,D), (C,D) and (D,C); lo0(C,C) is none of them"),
    ("game_interval_accept", "hi first entry +1", "(D,D) reads only (D,D), (C,D) and (D,C); hi0(C,C) is none of them"),
    ("game_interval_accept", "hi last entry +1", "hi1(D,D) = 2 only raises player 1's payoff at (D,D): deviating still pays 0 < 1"),
    # The reject box: temptation in [4,5], cooperation pays 3.
    ("game_interval_reject", "lo sign flip of a nonzero entry", "u0(C,C) in [-3,3] < 4 <= the temptation: (C,C) is never an equilibrium"),
    ("game_interval_reject", "lo nonzero entry halved", "u0(C,C) in [3/2,3] < 4 <= the temptation: (C,C) is never an equilibrium"),
    ("game_interval_reject", "hi first entry +1", "player 0 may now tie at 4, but player 1 still gets at most 3 at (C,C) and at least 4 by defecting"),
    ("game_interval_reject", "hi last entry +1", "hi1(D,D) is not read at (C,C): defecting still pays at least 4 > 3"),
    ("game_interval_reject", "p first entry +1", "at (D,C) player 1 gets 0 and gets 1 by defecting: never an equilibrium"),
    ("game_interval_reject", "p last entry +1", "at (C,D) player 0 gets 0 and gets 1 by defecting: never an equilibrium"),
    # The v0.1.8.1 families (step 18), 2026-12-18. Each entry was accepted by the Lean kernel (custodes check,
    # 29 of 1133 corruptions, plus "voter last entry +1" found on the confirmation run) and re-decided TRUE by
    # the family's re-check (check_core.py, check_lp.py, check_marginal.py, check_kan_bounds.py,
    # check_voting.py); the 26 corrupted copies in a Z3 family (all but the three coop_ entries, which have no Z3
    # decider) were also CONFIRMED by tools/independent/z3_certs.py.
    # Coalitions. Masks: v[3] = v({0,1}), v[5] = v({0,2}), v[6] = v({1,2}).
    # Glove game v = (0,0,0,1,0,1,0,1), core point x = (1,0,0); majority game v = (0,0,0,1,0,1,1,1), weights 1/2 on the pairs.
    ("coop_core_member", "v sign flip of a nonzero entry", "v({0,1}) = -1: x0 + x1 = 1 >= -1, so (1,0,0) still blocks no coalition and sums to v(N) = 1"),
    ("coop_core_member", "v nonzero entry halved", "v({0,1}) = 1/2: x0 + x1 = 1 >= 1/2, so (1,0,0) is still a core point"),
    ("coop_core_empty", "v nonzero entry halved", "v({0,1}) = 1/2: the pair weights give 1/4 + 1/2 + 1/2 = 5/4 > 1 = v(N), still a strict gap"),
    # Minimal infeasibility: rows -x0 - x1 <= -3, x0 <= 1, x1 <= 1; Farkas y = (1/3,1/3,1/3); deletion points (0,0), (3,0), (1,2).
    ("lp_iis", "A last entry +1", "row 2 becomes 2 x1 <= 1: y^T A = (0, 1/3) >= 0 and b.y = -1/3 < 0, and each deletion point still meets the kept rows"),
    ("lp_iis", "points first entry +1", "the point for deleting row 0 becomes (1,0): x0 <= 1 and x1 <= 1 still hold, x >= 0"),
    ("lp_iis", "points last entry +1", "the point for deleting row 2 becomes (1,3): -1 - 3 <= -3 and 1 <= 1 still hold, x >= 0"),
    # Marginal problems. 60 / 40 lower bound: target cell (1,1), l = 0, y = 0, attaining joint (0,3/5,2/5,0).
    ("marg_lower", "c first entry +1", "the target gains P(0,0), which is 0 in the attaining joint and >= 0 always: the least value is still 0, the dual y = 0 still fits"),
    ("marg_lower", "c last entry +1", "the target is 2 P(1,1): still at least 0 and 0 at the attaining joint"),
    ("marg_lower", "c nonzero entry halved", "the target is P(1,1) / 2: still at least 0 and 0 at the attaining joint"),
    ("marg_no_joint", "vars: vector lengthened", "a fourth variable no table reads: Specker's three pair tables still have no joint, the same Farkas y refutes it"),
    ("marg_no_joint", "y last entry +1", "y gains weight on the (X,Z) cell (1,1), whose table entry is 0: y.q is unchanged and M^T y only grows, still a refutation"),
    ("marg_nonidentified", "c last entry +1", "the target 2 P(1,1,1) is 0 under the even-parity joint and 1/2 under the odd one: still not identified"),
    ("marg_nonidentified", "c sign flip of a nonzero entry", "the target -P(1,1,1) is 0 and -1/4 under the two joints: still not identified"),
    ("marg_nonidentified", "c nonzero entry halved", "the target P(1,1,1) / 2 is 0 and 1/8 under the two joints: still not identified"),
    ("marg_verdict", "tau nonzero entry halved", "tau = 1/20 still lies strictly inside the range [0, 2/5]: abstain"),
    # Moderation.
    ("mod_conditional", "tau nonzero entry halved", "the band [4, 4] lies above tau = 7/4 as it lay above 7/2: accept"),
    ("mod_contrast", "tau nonzero entry halved", "3 + 1/4 < 4 as 3 + 1/2 < 4: the contrast still accepts"),
    # Collective decision.
    ("vote_borda", "missing data key 'scores'", "scores is an optional field: without it the claim is the winner set {B} alone, which holds"),
    ("vote_condorcet_winner", "ballots: drop last row", "two voters both rank A first: A beats B and C 2 to 0"),
    ("vote_condorcet_winner", "ballots: two rows swapped", "a profile is a multiset of ballots: their order changes no margin"),
    ("vote_copeland", "spec_id relabelled to Q.vote_plurality", "ballots A > B > C and B > A > C: one first place each, so the plurality winner set is also {A, B}"),
    ("vote_no_condorcet", "ballots: drop last row", "A > B > C and B > C > A: A and B tie, B beats C, A and C tie; each stated defeater beats or ties"),
    ("vote_no_condorcet", "ballots: extra row", "a second C > A > B: C beats A 3 to 1, A beats B 3 to 1, B and C tie 2 to 2; each stated defeater beats or ties"),
    ("vote_no_condorcet", "ballots: two rows swapped", "a profile is a multiset of ballots: their order changes no margin"),
    ("vote_not_manipulable", "ballots: extra row", "a third B > A > C: Borda elects B, voter 1's favourite, so no misreport gains"),
    ("vote_not_manipulable", "voter first entry +1", "voter 2 also ranks B first and Borda elects B: no misreport gains"),
    ("vote_not_manipulable", "voter last entry +1", "voter 2 also ranks B first and Borda elects B: no misreport gains"),
    ("vote_plurality", "counts first entry +1", "A gets 5 first places against 3 and 2: still the only plurality winner"),
    ("vote_plurality", "counts last entry +1", "C gets 3 first places, A still 4 and B 3: A is still the only plurality winner"),
    # Boolean certificates (F3b, step 18 pass s18c), 2026-12-18. An unsatisfiability claim survives any change
    # that only strengthens the formula. Each entry was accepted by the Lean kernel (5 of 51 corruptions of the
    # two Boolean certificates) and re-decided TRUE by python/check_sat.py (PASS=5 FAIL=0) and by Z3
    # (tools/independent/z3_certs.py --cert, family sat, 5/5 CONFIRMED). arrow_base had none.
    # sat_unsat is pigeonhole 4 into 3: variables 1..12, four at-least-one rows of three, eighteen at-most-one pairs.
    ("sat_unsat", "nvars first entry +1", "variable 13 occurs in no clause: the same 22 clauses, still unsatisfiable, the same proof refutes them"),
    ("sat_unsat", "nvars last entry +1", "variable 13 occurs in no clause: the same 22 clauses, still unsatisfiable, the same proof refutes them"),
    ("sat_unsat", "cnf: drop last column", "every clause loses its last literal, so each is stronger: the unit clauses -1 and -2 already falsify the row 1 or 2"),
    ("sat_unsat", "cnf: extra row", "the added row repeats a clause of the formula: the same constraints, still unsatisfiable"),
    ("sat_unsat", "cnf: ragged", "the row 1 or 2 or 3 becomes 1 or 2, a stronger clause: still unsatisfiable"),
    # Evolutionary stability and exact potentials (v0.1.9 stage 2, step 4c). Each entry was accepted by the Lean kernel and
    # re-decided TRUE by python/check_evolution.py and by Z3 (tools/independent/z3_certs.py --cert). game_ess and
    # game_potential had none. game_not_ess: A = (2,0;0,1), y = strategy 0. game_no_potential: matching pennies, the loop of
    # players 0 and 1 from (0,0), whose gains add up to -8.
    ("game_not_ess", "A first entry +1", "strategy 0 then earns 1 against x = (1/3,2/3), more than the 7/9 of x itself: it enters by the first condition"),
    ("game_no_potential", "u first entry +1", "u0(0,0) = 2: the loop from (0,0) then adds up to -9"),
    ("game_no_potential", "u last entry +1", "u1(1,1) = 0: the loop from (0,0) then adds up to -7"),
    ("game_no_potential", "u sign flip of a nonzero entry", "u0(0,0) = -1: the loop from (0,0) then adds up to -6"),
    ("game_no_potential", "u nonzero entry halved", "u0(0,0) = 1/2: the loop from (0,0) then adds up to -15/2"),
    ("game_no_potential", "players' payoff tables swapped", "matching pennies with the roles exchanged: the loop from (0,0) then adds up to 8"),
    # Imaging (v0.1.9 stage 2, step 8). img_stack is a chain of three stages, errors 1, 1/2, 1/2, factors 1, 3, 1, start
    # error 0: U = 4, M = 2, t = 5. Each entry was accepted by the Lean kernel and re-decided TRUE by
    # python/check_imaging_specs.py and by Z3 (tools/independent/z3_certs.py --cert). img_grid had none.
    ("img_stack", "L first entry +1", "the first factor meets only the start error, which is 0: the bound stays 4, and its weight 1 stays covered"),
    ("img_stack", "kernel sign flip", "a factor covers the absolute weights: each of them is still covered by the factor of its stage"),
    ("img_stack", "kernel nonzero entry halved", "smaller absolute weights: each of them is still covered by the factor of its stage"),
    ("img_stack", "kernel: drop last column", "one weight fewer in every stage: each of them is still covered by the factor of its stage, and the first stage then lists none"),
    ("img_stack", "kernel: ragged", "the first stage lists no weights any more: its factor is then taken as stated"),
    ("img_stack", "M first entry +1", "M = 3 is still at most U = 4 and below t = 5: pass"),
    ("img_stack", "M last entry +1", "M = 3 is still at most U = 4 and below t = 5: pass"),
    ("img_stack", "M nonzero entry halved", "M = 1 is still at most U = 4 and below t = 5: pass"),
    ("img_stack", "t first entry +1", "a budget of 6 is still above U = 4: pass"),
    ("img_stack", "t last entry +1", "a budget of 6 is still above U = 4: pass"),
]
STILL_TRUE = [t for t in _STILL_TRUE_ALL if t[2]]

# What `validate` is designed to catch on its own: anything wrong with the FORM of a certificate.
# Wrong numbers in a well-formed certificate are the kernel's job, so validate passing them is by design.
VALIDATE_MUST_CATCH = {"integrity", "type", "encoding", "shape", "schema"}
VALIDATE_EXEMPT = ("transposed",)  # a transposed square matrix keeps its form; only its numbers change


def still_true(cert: str, label: str) -> str | None:
    for c, pre, why in STILL_TRUE:
        if c in ("*", cert) and label.startswith(pre):
            return why
    return None


# ---------------------------------------------------------------- running

def _run(exe: str, root: str | None, layer: str, path: Path) -> LayerOut:
    args = [exe] + (["--root", root] if root else []) + ["--json", "cert", layer, str(path)]
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=900, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"exit": 2, "msg": "timeout"}
    except OSError as e:
        return {"exit": 2, "msg": f"cannot run {exe}: {e}"}
    lines = p.stdout.strip().splitlines() or p.stderr.strip().splitlines() or [""]
    msg = lines[-1]
    try:
        j: object = json.loads(msg)
        # the last line may be any JSON value (a number, a list); only an object carries a verdict
        if _is_obj(j):
            msg = j.get("reason") or j.get("verdict") or msg
    except ValueError:
        pass
    return {"exit": p.returncode, "msg": str(msg)[:300]}


def _is_checkout(d: Path) -> bool:
    return (d / "gates").is_dir() and (d / "lean").is_dir()


def _find_root(given: str | None) -> Path | None:
    """The Lean project for the kernel layer: --root; else $CUSTODES_ROOT or a clone at or above the current
    folder; else (v0.1.8.2 item 5) the kernel root `custodiet setup lean` made, if it exists. A workspace given as
    --root or $CUSTODES_ROOT is not a Lean project: the setup's kernel root stands in for it."""
    from . import leansetup, workspace
    if given and not workspace.is_workspace(Path(given)):
        return Path(given)
    env = os.environ.get("CUSTODES_ROOT")
    if env and not workspace.is_workspace(Path(env)):
        return Path(env)
    d = Path.cwd().resolve()
    for cand in [d, *d.parents]:
        for c in (cand, cand / "custodes"):
            if _is_checkout(c):
                return c
    kr = leansetup.kernel_root()
    return kr if (kr / leansetup.MARKER).is_file() else None


def _kernel_status(root: Path | None) -> tuple[bool, str]:
    """(usable, reason): the reason names exactly what is missing."""
    from . import leansetup
    if root is None:
        return False, ("no checkout found and Lean is not set up for this install: run `custodiet setup lean` "
                       "(online once), or pass --root a built clone of custodiet-scientiam, or set CUSTODES_ROOT")
    if leansetup.is_kernel_root(root) and not _is_checkout(root):
        ok, why = leansetup.status(root.parent)
        return ok, (f"Lean set up by `custodiet setup lean`: {why}" if ok else why)
    if not (root / "lean").is_dir():
        return False, f"{root} has no lean/ folder"
    lake = shutil.which("lake") or (str(Path.home() / ".elan" / "bin" / "lake") if (Path.home() / ".elan" / "bin").is_dir() else None)
    if not lake:
        return False, "Lean (elan/lake) is not installed"
    if not (root / "lean" / ".lake" / "build").is_dir():
        return False, f"the Lean project in {root / 'lean'} is not built yet (run `lake build` there)"
    return True, f"Lean project found and built at {root / 'lean'}"


def _env_checks(exe: str) -> list[EnvRow]:
    rows: list[EnvRow] = []
    def add(name: str, ok: bool, detail: str) -> None:
        rows.append({"check": name, "ok": ok, "detail": detail})
    try:
        p = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=60)
        add("custodiet command runs", p.returncode == 0 and "usage: custodiet" in p.stdout, exe)
    except OSError as e:
        add("custodiet command runs", False, str(e))
    alias = shutil.which("custodes") or (Path(exe).with_name("custodes" + Path(exe).suffix).exists() and "next to custodiet")
    add("custodes alias installed", bool(alias), str(alias or "not found"))
    try:
        from importlib.metadata import version
        add("Python package metadata", True, f"custodiet-scientiam {version('custodiet-scientiam')}")
    except Exception as e:  # running from a source checkout
        add("Python package metadata", True, f"not installed as a distribution ({type(e).__name__}); running from source")
    try:
        importlib.import_module(".specs", __package__)
        add("custodes_cert imports", True, str(Path(__file__).parent))
    except Exception as e:
        add("custodes_cert imports", False, repr(e))
    try:
        importlib.import_module("flint")
        add("python-flint (optional, [fast])", True, "present")
    except ImportError:
        add("python-flint (optional, [fast])", True, "not installed; exact arithmetic falls back to fractions")
    from . import pyenv
    ps = pyenv.status()
    add("Python interpreter", True, f"{ps['version']} ({'free-threaded' if ps['free_threaded'] else 'standard'}): {ps['advice']}")
    n = len(list(CERTS.glob("*.json"))) if CERTS.is_dir() else 0
    add("bundled known-correct certificates", n == N_BUNDLED, f"{n} found in {CERTS} (expected {N_BUNDLED})")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="custodiet selftest", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--exe", help="the custodiet executable to test (default: the one on PATH)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--kernel", action="store_true", help="require the Lean kernel layer (error if unavailable)")
    g.add_argument("--no-kernel", action="store_true", help="skip the Lean kernel layer")
    ap.add_argument("--root", help="checkout for the kernel layer (default: $CUSTODES_ROOT, else searched upwards)")
    ap.add_argument("--out", default=".", help="where to write the report (default: current directory)")
    ap.add_argument("--jobs", type=int, default=min(12, os.cpu_count() or 1), help="parallel checks (default: min(12, CPUs))")
    ap.add_argument("--quiet", action="store_true", help="print only the bottom line")
    a = ap.parse_args(argv)

    if not a.quiet:
        from . import pyenv
        pyenv.check(quiet_if_ok=True)  # on 3.13t: explain, and offer a 3.14t environment (asks first)
    from .workspace import custodiet_exe
    exe = a.exe or custodiet_exe() or shutil.which("custodes")
    if not exe:
        print("selftest: no custodiet executable found; pass --exe", file=sys.stderr)
        return 2
    env = _env_checks(exe)
    if not any(r["check"] == "bundled known-correct certificates" and r["ok"] for r in env):
        print(f"selftest: bundled certificates missing from {CERTS}", file=sys.stderr)
        return 2
    root = _find_root(a.root)
    k_ok, k_why = _kernel_status(root)
    if a.no_kernel:
        k_ok, k_why = False, "skipped on request (--no-kernel)"
    elif a.kernel and not k_ok:
        print(f"selftest: --kernel given but the kernel layer is unavailable: {k_why}", file=sys.stderr)
        return 2
    layers = LAYERS if k_ok else LAYERS[:2]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cases: list[tuple[str, str, str, str, Cert]] = []
    for f in sorted(CERTS.glob("*.json")):
        cert = json.loads(f.read_text(encoding="utf-8"))
        cases.append((f.stem, cert.get("spec_id", "?"), "A", "original (known correct)", cert))
        for fam, label, c in variants(cert):
            cases.append((f.stem, cert.get("spec_id", "?"), fam, label, c))

    def say(*x: object) -> None:
        if not a.quiet:
            print(*x, flush=True)
    say(f"custodiet selftest: {len(cases)} certificates, layers: {', '.join(layers)}, {a.jobs} jobs")
    if not k_ok:
        say(f"  kernel layer skipped: {k_why}")
    rootarg = str(root) if (k_ok and root) else None
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="custodiet-selftest-") as tmp:
        jobs: list[tuple[str, str, str, str, Path]] = []
        for i, (name, spec, fam, label, c) in enumerate(cases):
            p = Path(tmp) / f"{name}__{i:04d}.json"
            p.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
            jobs.append((name, spec, fam, label, p))

        def work(j: tuple[str, str, str, str, Path]) -> Result:
            name, spec, fam, label, p = j
            why = None if fam == "A" else still_true(name, label)
            r: Result = {"cert": name, "spec_id": spec, "family": fam, "label": label,
                         "should_accept": fam == "A" or why is not None, "why_true": why, "layers": {}}
            for layer in layers:
                r["layers"][layer] = _run(exe, rootarg, layer, p)
            return r

        with ThreadPoolExecutor(max(1, a.jobs)) as ex:
            results = list(ex.map(work, jobs))
    secs = time.monotonic() - t0

    summary, problems, by_design = _analyse(results, layers, env, {"ran": k_ok, "why": k_why}, round(secs, 1))
    (out / "custodiet-selftest-results.json").write_text(
        json.dumps({"summary": summary, "environment": env, "problems": problems,
                    "results": [_flat(r) for r in results]},
                   indent=1, ensure_ascii=False), encoding="utf-8")
    rp = out / "custodiet-selftest-report.md"
    rp.write_text(_report(results, layers, summary, problems, by_design, env, exe), encoding="utf-8")
    print(summary["bottom_line"])
    say(f"report: {rp.resolve()}")
    return 1 if problems else 0


def _flat(r: Result) -> dict[str, object]:
    """The result as the results JSON has it: the layer outcomes as top-level keys after the others."""
    flat: dict[str, object] = {k: v for k, v in r.items() if k != "layers"}
    flat.update(r["layers"])
    return flat


def _refused(r: Result, layer: str) -> bool:
    """A real refusal: not the recheck layer's 'no checker for this type'."""
    x = r["layers"][layer]
    return x["exit"] != 0 and not (layer == "recheck" and "no Rust re-check" in x["msg"])


def _expect(r: Result, layer: str) -> str:
    """What the layer is designed to do with this certificate: 'accept', 'refuse', or 'any'."""
    if r["should_accept"]:
        if layer == "recheck":
            return "any"  # advisory: 'no verdict' (an older program) is allowed, no other refusal is (_analyse)
        return "accept"
    if layer in ("recheck", "check"):
        return "refuse"   # the re-check covers every kind (rust/custodes-check/src/recheck.rs)
    if layer == "validate":
        must = r["family"] in VALIDATE_MUST_CATCH and not any(x in r["label"] for x in VALIDATE_EXEMPT)
        return "refuse" if must else "any"
    return "any"


def _analyse(results: list[Result], layers: Sequence[str], env: list[EnvRow], kernel: KernelInfo,
             seconds: float) -> tuple[Summary, list[Problem], list[Result]]:
    good = [r for r in results if r["should_accept"]]
    bad = [r for r in results if not r["should_accept"]]
    stats: dict[str, LayerStats] = {}
    problems: list[Problem] = []
    for e in env:
        if not e["ok"]:
            problems.append({"where": "install", "cert": "", "label": e["check"], "expected": "works",
                             "got": "failed", "why": e["detail"]})
    for l in layers:
        no_verdict = [r for r in results if l == "recheck" and r["layers"][l]["exit"] == 2 and "no Rust re-check" in r["layers"][l]["msg"]]
        stats[l] = {
            "false_accepts": sum(r["layers"][l]["exit"] == 0 for r in bad),
            "false_rejects": sum(r["layers"][l]["exit"] != 0 and r not in no_verdict for r in good),
            "no_verdict": len(no_verdict),
            "caught": sum(r["layers"][l]["exit"] != 0 for r in bad)}
        for r in results:
            want = _expect(r, l)
            got = "accept" if r["layers"][l]["exit"] == 0 else "refuse"
            if want != "any" and want != got:
                problems.append({"where": l, "cert": r["cert"], "label": r["label"], "family": r["family"],
                                 "expected": want, "got": got, "why": r["layers"][l]["msg"]})
            if l == "recheck" and r["should_accept"] and (r["layers"][l]["exit"] == 1 or _refused(r, l)):
                # exit 1: the re-check calls the claim false; any other: refused by form, timed out or crashed
                got = "contradicted" if r["layers"][l]["exit"] == 1 else f"not decided (exit {r['layers'][l]['exit']})"
                problems.append({"where": l, "cert": r["cert"], "label": r["label"], "family": r["family"],
                                 "expected": "accept or no verdict", "got": got, "why": r["layers"][l]["msg"]})
    # By-design passes: wrong numbers in well-formed certificates that validate lets through (the kernel's job).
    by_design = [r for r in bad if r["layers"]["validate"]["exit"] == 0]
    deep = "check" if "check" in layers else "validate"
    L = stats[deep]
    if problems:
        bottom_line = (f"SELFTEST FAIL: {len(problems)} result(s) did not match the design; "
                            "the report lists where and why.")
    elif deep == "check":
        bottom_line = (f"SELFTEST PASS: everything behaved as designed. The full check let {L['false_accepts']} of "
                            f"{len(bad)} wrong certificates through and raised {L['false_rejects']} false alarms on "
                            f"{len(good)} correct ones.")
    else:
        bottom_line = (f"SELFTEST PASS (without the Lean kernel): the install works and every malformed "
                            f"certificate was refused. {len(by_design)} well-formed certificates with wrong numbers "
                            f"passed validate, as designed; only the kernel layer decides those, and it did not run.")
    s: Summary = {"certificates": len(results), "should_accept": len(good), "should_refuse": len(bad),
                  "layers": stats, "bottom_line": bottom_line, "passed": not problems, "kernel": kernel,
                  "seconds": seconds}
    return s, problems, by_design


def _report(results: list[Result], layers: Sequence[str], s: Summary, problems: list[Problem],
            by_design: list[Result], env: list[EnvRow], exe: str) -> str:
    import platform
    ver = next((e["detail"] for e in env if e["check"] == "Python package metadata"), "")
    good, bad = s["should_accept"], s["should_refuse"]
    kern = "check" in layers
    L = s["layers"]
    w = ["# Custodiet Scientiam self-test report\n",
         f"{ver} | {platform.system()} {platform.machine()} | Python {platform.python_version()} | "
         f"{datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')} | {s['seconds']} s\n",
         f"Executable tested: `{exe}`\n", "## Bottom line\n", f"**{s['bottom_line']}**\n"]
    if kern:
        w.append(f"- Wrong certificates accepted by the full check: **{L['check']['false_accepts']}** of {bad}.")
        w.append(f"- False alarms on correct certificates: **{L['check']['false_rejects']}** of {good}.")
    else:
        w.append(f"- Lean kernel layer: **not run**. Reason: {s['kernel']['why']}.")
        w.append(f"- Without it, {len(by_design)} certificates with wrong numbers but correct form passed. That is the "
                 "designed split: `validate` checks the form, the kernel checks the mathematics. To test the "
                 "mathematics too, run `custodiet setup lean` once (online) and rerun `custodiet selftest`; or "
                 "rerun it from inside a clone whose `lean/` folder is built.")
    w.append(f"- Malformed certificates (bad type, encoding, shape, keys, schema, fingerprint) refused by "
             f"`validate`: {sum(r['layers']['validate']['exit'] != 0 for r in results if _expect(r, 'validate') == 'refuse')} of "
             f"{sum(_expect(r, 'validate') == 'refuse' for r in results)}.")
    w.append(f"- Results that did not match the design: **{len(problems)}**.\n")
    w.append("## Where and why things went wrong\n")
    if not problems:
        w.append("Nothing. Every result matched what the system is designed to do.\n")
    else:
        w.append("| where | certificate | corruption | expected | got | why (the tool's message) |\n|---|---|---|---|---|---|")
        for p in problems:
            w.append(f"| {p['where']} | {p['cert']} | {p['label']} | {p['expected']} | {p['got']} | {p['why'][:160].replace('|', '/')} |")
        w.append("")
    w.append("## Install checks\n")
    w.append("| check | result | detail |\n|---|---|---|")
    w += [f"| {e['check']} | {'ok' if e['ok'] else 'FAILED'} | {e['detail']} |" for e in env]
    w.append(f"| Lean kernel layer | {'ran' if kern else 'skipped'} | {s['kernel']['why']} |\n")
    w.append("## What was tested\n")
    nA = sum(r["family"] == "A" for r in results)
    w.append(f"{nA} known-correct certificates and {len(results) - nA} corrupted copies. Except for the naive tamper, "
             "every corrupted copy had its sha256 fingerprint recomputed (anyone can do that), so only a check that "
             "reads the certificate can catch it.\n")
    w.append("| family | what was changed |\n|---|---|")
    w += [f"| {f} | {FAM_DESC[f]} |" for f in FAMS]
    w.append(f"\nGround truth: {good} certificates should be accepted (the originals, plus corruptions that still state "
             f"a true, well-formed claim; listed at the end). The other {bad} should be refused.\n")
    w.append("## False accepts and false rejects, per layer\n")
    w.append("False accept: a wrong certificate got through. False reject: a false alarm on a correct one. "
             "No verdict: the program tested has no re-check for that certificate kind (this version has one for "
             "every kind).\n")
    w.append("| layer | what it is for | should refuse | false accepts | should accept | false rejects | no verdict |\n"
             "|---|---|---|---|---|---|---|")
    role = {"validate": "form: keys, encodings, shapes, fingerprint", "recheck": "advisory second opinion (Rust)",
            "check": "the mathematics (Lean kernel)"}
    for l in layers:
        w.append(f"| {l} | {role[l]} | {bad} | {L[l]['false_accepts']} | {good} | {L[l]['false_rejects']} | {L[l]['no_verdict']} |")
    w.append("\n`validate` false accepts are wrong numbers in well-formed certificates: by design those are the kernel's job.\n")
    w.append("## Caught, by family\n")
    w.append("| family | corrupted | " + " | ".join(f"caught by {l}" for l in layers) + " |\n|---|---" + "|---" * len(layers) + "|")
    for f in FAMS:
        rs = [r for r in results if r["family"] == f]
        if rs:
            w.append(f"| {f} | {len(rs)} | " + " | ".join(str(sum(_refused(r, l) for r in rs)) for l in layers) + " |")
    w.append("\n`recheck` counts only real refusals. It covers every certificate kind and is advisory: only the Lean "
             "kernel decides. A wrong certificate it accepts, or a correct one it contradicts or fails to decide, is a "
             "result that did not match the design. No verdict, as defined above, is not such a failure.")
    w.append("\n## Corruptions that still state something true (counted as should-accept)\n")
    w.append("| certificate | corruption | why it is still true |\n|---|---|---|")
    w += [f"| {r['cert']} | {r['label']} | {r['why_true']} |" for r in results if r["why_true"]]
    w.append("\nEvery verdict for every certificate: custodiet-selftest-results.json\n")
    return "\n".join(w)


if __name__ == "__main__":
    sys.exit(main())
