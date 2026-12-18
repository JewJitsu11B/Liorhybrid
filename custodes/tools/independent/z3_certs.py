#!/usr/bin/env python3
"""Z3: a third, independent decision procedure for seven claim families (unique_solve, posdef, farkas, lp,
games, moderation, voting).

What it decides (the CLAIM, never the witness):

* Q.unique_solve  (A, x, b): "A x = b and every y with A y = b equals x". Z3 gets the negation,
  Or(A x != b, exists y: A y = b and y != x), over exact rationals (QF_LRA). unsat = claim holds.
  The witness B (the inverse) is never read.
* Q.posdef / QI.posdef (A): Mathlib's PosDef, i.e. A symmetric (Hermitian) and x* A x > 0 for every
  nonzero x. Z3 gets the negation, Or(not symmetric, exists x != 0 with x* A x <= 0), in nonlinear
  real arithmetic (QF_NRA, nlsat, a complete decision procedure). For QI the vector is z = u + i v and
  x* A x is expanded algebraically into its real part over (u, v). unsat = claim holds. The witness
  L, dv is never read. A second, independent exact check (Sylvester: all leading principal minors
  of the symmetric (or the 2n x 2n real form of the Hermitian) matrix are > 0, by Fraction
  elimination written here) must give the same verdict, or the run is an internal error.
* Farkas / marginal infeasibility: the systems `M q = p, q >= 0` that the Farkas witnesses in
  lean/Custodes/Algebra/Marginal.lean refute are parsed from that file (margMat built from its
  documented meaning), and Z3 decides feasibility directly (unsat = infeasible). The witness y is
  never read. The checkGlobal system there is decided too (sat = it glues). The 200 seeded trials of
  python/check_marginal.py (whose feasibility verdicts rest on floating-point LP alone) are
  regenerated from that script's recipe and decided exactly.

* Q.lp_optimal / Q.lp_infeasible / Q.lp_unbounded (A, b, c, v): maximize c.x over A x <= b, x >= 0.
  Optimal: some feasible x has c.x = v (sat) and none has c.x > v (unsat), both QF_LRA. Infeasible: the
  constraint set alone is unsat. Unbounded: the claim with its quantifiers, "for all M some feasible x
  has c.x > M"; Z3 gets the negation (exists M bounding c.x on the whole feasible set) and decides it
  by quantifier elimination in linear real arithmetic. The witnesses (x, y, r) are never read.

* Q.game_* (s, u): finite strategic games. A pure choice is a set of one-hot Booleans, so existence is a
  real existential for Z3. Pure equilibrium: no (player, strategy) deviation gains (unsat). No pure
  equilibrium: no profile is one (unsat). Mixed / eps equilibrium: no player gains (more than eps) by ANY
  mixture, as real variables (QF_LRA unsat), so the pure-deviation reduction the Lean proof uses is not
  assumed here. Dominated / undominated: some mixture strictly beats the strategy against every profile
  of the others (sat / unsat). Pareto: some outcome dominates p (sat / unsat). Witnesses (mu, beta, q)
  are never read; for mixed and eps the profile sigma is the claim itself. Correlated: Z3 picks one
  incentive constraint (one-hot) whose gain is positive (unsat = equilibrium). Zero-sum value: two real
  LPs, a guarantee of v for player 0 and a hold to v by player 1 (both sat; sigma is never read). Interval:
  every payoff entry is a real variable in its box; accept = no table breaks the equilibrium, reject = no
  table makes one, abstain = both kinds exist (u_yes, u_no are never read).

* Q.mod_conditional / Q.mod_contrast (family moderation): one or two strata of a finite Lawvere space with
  observations. Every response is a vector of nonnegative real variables, admissible when it agrees with the
  observations and is nonexpansive along every finite distance. The verdict is decided from the data alone
  (QF_LRA): an admissible response (pair) at or below tau, and one at or above tau, each sat or unsat;
  accept = none at or below, reject = none at or above, abstain = both exist. The metric and the
  consistency of each stratum are part of the claim (a broken triangle or inconsistent data make it false).
  The reported bounds L, U are never read.

* Q.vote_* (family voting, F3 collective decision): the profile is data, and every ballot must be a ranking
  of the n alternatives (otherwise the input is REFUSED). Condorcet winner: Z3 picks an alternative the claimed
  x does not beat (unsat = holds); no Condorcet winner: Z3 picks a winner (unsat = holds); plurality, Borda,
  Copeland winner sets: Z3 picks an alternative that breaks the stated set (unsat = holds); manipulation: a
  misreport as a one-hot permutation matrix, the rule's scores linear in it (Copeland through If on the
  pairwise margins), the outcome as the first maximiser of the tie-break order (sat = manipulable, unsat = not
  manipulable; a voter who does not exist makes both claims false). The witnesses (defeaters, misreport, the
  Borda scores field) are never read.
* Q.marg_upper / Q.marg_lower / Q.marg_verdict / Q.marg_nonidentified / Q.marg_no_joint (family lp): the
  Frechet class of real joint distributions matching the tables, its marginalization rows built here. A bound
  is sharp iff a member attains it (sat) and none goes beyond it (unsat); the verdict from members on each
  side of tau, with both stated bounds decided the same way; non-identification from two members with
  different targets (sat); no joint from the class alone (unsat). The witnesses are never read.
* Q.lp_iis (family lp, A, b, rows): the listed rows with x >= 0 are infeasible (unsat) and every one-row
  deletion is feasible (sat). The Farkas vector and the deletion points are never read.

Shares no code with python/custodes_cert or rust/: certificates are read as JSON only. The G5
generated certificates are produced by a subprocess that prints them as JSON.

Anything else (Q.inverse, Q.det, Q.nullity, ...) passed with --cert is REFUSED as out of scope.
Planted faults (tools/independent/fixtures/z3/faults.toml) corrupt the claim; each must make Z3
disagree (or be refused). Exit 0 only if every genuine claim is confirmed and every fault is caught;
1 otherwise; 2 on an internal error (Z3 unknown, parse failure, GIL enabled).

Usage:
    z3_certs.py [--result FILE]            full sweep: repo certificates, Marginal.lean, faults
    z3_certs.py --cert FILE [--cert FILE]  decide the given certificates only
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import itertools
import json
import operator
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Protocol, cast

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tool itself runs on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise SystemExit("z3_certs.py needs Python 3.11+ (tomllib)")


def gil_enabled() -> bool:
    if sys.version_info >= (3, 13):
        return sys._is_gil_enabled()
    return True     # no free-threaded build before 3.13: the GIL is always on


# ---------------------------------------------------------------- the Z3 API used here, typed
# z3-solver ships no type information (no py.typed, unannotated source). These Protocols state the
# part of its API this file uses; the module itself crosses the boundary once, as Any, below.

class Z3Context(Protocol):
    def ref(self) -> object: ...


class Z3Bool(Protocol):
    def sexpr(self) -> str: ...


class Z3Arith(Protocol):
    def sexpr(self) -> str: ...
    def __add__(self, other: Z3Arith, /) -> Z3Arith: ...
    def __sub__(self, other: Z3Arith, /) -> Z3Arith: ...
    def __mul__(self, other: Z3Arith, /) -> Z3Arith: ...
    def __neg__(self) -> Z3Arith: ...
    def __le__(self, other: Z3Arith | int, /) -> Z3Bool: ...
    def __ge__(self, other: Z3Arith | int, /) -> Z3Bool: ...
    def __gt__(self, other: Z3Arith | int, /) -> Z3Bool: ...
    def __lt__(self, other: Z3Arith | int, /) -> Z3Bool: ...


class Z3Value(Protocol):
    """A model value (z3 numeral); as_fraction exists on the rational ones."""
    def sexpr(self) -> str: ...
    def as_fraction(self) -> Fraction: ...


class Z3Result(Protocol):
    r: int


class Z3Model(Protocol):
    def eval(self, t: Z3Arith | Z3Bool, model_completion: bool = False) -> Z3Value: ...


class Z3Solver(Protocol):
    def set(self, key: str, value: int) -> None: ...
    def check(self) -> Z3Result: ...
    def reason_unknown(self) -> str: ...
    def add(self, *fs: Z3Bool) -> None: ...
    def model(self) -> Z3Model: ...


class Z3Module(Protocol):
    unknown: Z3Result
    sat: Z3Result
    unsat: Z3Result
    def Context(self) -> Z3Context: ...
    def RealVal(self, v: str | int, ctx: Z3Context) -> Z3Arith: ...
    def Real(self, name: str, ctx: Z3Context) -> Z3Arith: ...
    def BoolVal(self, v: bool, ctx: Z3Context) -> Z3Bool: ...
    def And(self, *fs: Z3Bool) -> Z3Bool: ...
    def Or(self, *fs: Z3Bool) -> Z3Bool: ...
    def Not(self, f: Z3Bool) -> Z3Bool: ...
    def SolverFor(self, logic: str, ctx: Z3Context | None = None) -> Z3Solver: ...
    def Solver(self, ctx: Z3Context | None = None) -> Z3Solver: ...
    def ForAll(self, vs: list[Z3Arith], body: Z3Bool) -> Z3Bool: ...
    def Implies(self, a: Z3Bool, b: Z3Bool) -> Z3Bool: ...
    def Bool(self, name: str, ctx: Z3Context) -> Z3Bool: ...
    def If(self, c: Z3Bool, a: Z3Arith, b: Z3Arith) -> Z3Arith: ...
    def is_rational_value(self, v: Z3Value) -> bool: ...
    def is_true(self, v: Z3Value) -> bool: ...


_z3_untyped: Any = importlib.import_module("z3")    # untyped third-party module: the one Any boundary
z3: Z3Module = _z3_untyped


def zeq(a: Z3Arith, b: Z3Arith | int) -> Z3Bool:
    """The Z3 term a == b. z3 overloads == to build a term; typeshed types operator.eq as Any."""
    t: Z3Bool = operator.eq(a, b)
    return t


def zne(a: Z3Arith, b: Z3Arith | int) -> Z3Bool:
    """The Z3 term a != b (z3 builds Distinct(a, b)); typeshed types operator.ne as Any."""
    t: Z3Bool = operator.ne(a, b)
    return t


ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).resolve().parent / "fixtures" / "z3"
MARGINAL_LEAN = ROOT / "lean" / "Custodes" / "Algebra" / "Marginal.lean"
CHECK_MARGINAL = ROOT / "python" / "check_marginal.py"
CERT_DIRS = [ROOT / "python" / "examples", ROOT / "python" / "custodes_cert" / "selftest_certs",
             ROOT / "python" / "corpus" / "lp", ROOT / "python" / "corpus" / "games"]
FAMILY_OF = {"Q.unique_solve": "unique_solve", "Q.posdef": "posdef", "QI.posdef": "posdef",
             "Q.lp_optimal": "lp", "Q.lp_infeasible": "lp", "Q.lp_unbounded": "lp",
             "Q.game_pure_nash": "games", "Q.game_no_pure_nash": "games", "Q.game_mixed_nash": "games",
             "Q.game_eps_nash": "games", "Q.game_dominated": "games", "Q.game_undominated": "games",
             "Q.game_pareto_efficient": "games", "Q.game_pareto_dominated": "games",
             "Q.game_correlated": "games", "Q.game_not_correlated": "games", "Q.game_zero_sum_value": "games",
             "Q.game_interval_accept": "games", "Q.game_interval_reject": "games",
             "Q.game_interval_abstain": "games"}
FAMILIES = ("unique_solve", "posdef", "farkas", "lp", "games", "moderation", "voting")
# F4 moderation (v0.1.8.1 step 6): its own family, its own worker
CERT_DIRS.append(ROOT / "python" / "corpus" / "moderation")
FAMILY_OF.update({"Q.mod_conditional": "moderation", "Q.mod_contrast": "moderation"})
# F3 collective decision (v0.1.8.1 step 9): its own family, its own worker
CERT_DIRS.append(ROOT / "python" / "corpus" / "voting")
FAMILY_OF.update({s: "voting" for s in ("Q.vote_condorcet_winner", "Q.vote_no_condorcet", "Q.vote_plurality",
                                        "Q.vote_borda", "Q.vote_copeland", "Q.vote_manipulable",
                                        "Q.vote_not_manipulable")})
# Marginal problems (v0.1.8.1 step 11): linear real arithmetic over the Frechet class, family lp
CERT_DIRS.append(ROOT / "python" / "corpus" / "marginal")
FAMILY_OF.update({s: "lp" for s in ("Q.marg_upper", "Q.marg_lower", "Q.marg_verdict", "Q.marg_nonidentified",
                                    "Q.marg_no_joint")})
TIMEOUT_MS = 120_000
MAX_THREADS = 3


class Refused(Exception):
    """The input is out of scope or malformed; the reason names why."""


class Internal(Exception):
    """Z3 returned unknown, two exact procedures disagreed, or an input could not be parsed."""


# ---------------------------------------------------------------- exact input decoding (no floats)

def _no_float(s: str) -> Any:
    raise Refused(f"float_in_certificate: JSON float {s!r} (claims must be exact rationals)")


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(), parse_float=_no_float)
    except json.JSONDecodeError as e:
        raise Refused(f"malformed_json: {e}") from e


def as_list(v: object) -> list[object] | None:
    """v as a JSON array (its elements not yet inspected), or None."""
    if isinstance(v, list):
        return cast("list[object]", v)      # proven by the isinstance just above
    return None


def as_dict(v: object) -> dict[object, object] | None:
    """v as a JSON object, or None."""
    if isinstance(v, dict):
        return cast("dict[object, object]", v)      # proven by the isinstance just above
    return None


def q(v: object) -> Fraction:
    if isinstance(v, bool) or not isinstance(v, (str, int)):
        raise Refused(f"malformed_rational: {v!r}")
    try:
        return Fraction(v)
    except (ValueError, ZeroDivisionError) as e:
        raise Refused(f"malformed_rational: {v!r}") from e


def json_rows(M: object) -> list[list[object]]:
    """M as a list of JSON arrays; every row is checked before any entry is decoded."""
    rows = as_list(M)
    out = [] if rows is None else [as_list(r) for r in rows]
    if rows is None or any(r is None for r in out):
        raise Refused("malformed_matrix")
    return [r for r in out if r is not None]


def qmat(M: object) -> list[list[Fraction]]:
    return [[q(v) for v in r] for r in json_rows(M)]


def qimat(M: object) -> list[list[tuple[Fraction, Fraction]]]:
    out: list[list[tuple[Fraction, Fraction]]] = []
    for r in json_rows(M):
        row: list[tuple[Fraction, Fraction]] = []
        for v in r:
            pair = as_list(v)
            if not (pair is not None and len(pair) == 2):
                raise Refused(f"malformed_gaussian_rational: {v!r}")
            row.append((q(pair[0]), q(pair[1])))
        out.append(row)
    return out


def square(M: list[list[Any]]) -> int:
    n = len(M)
    if n == 0 or any(len(r) != n for r in M):
        raise Refused("malformed_matrix: not square")
    return n


# ---------------------------------------------------------------- Z3 helpers (every term in ctx)

def rv(x: Fraction, ctx: Z3Context) -> Z3Arith:
    return z3.RealVal(f"{x.numerator}/{x.denominator}", ctx)


def zsum(terms: list[Z3Arith], ctx: Z3Context) -> Z3Arith:
    acc: Z3Arith = z3.RealVal(0, ctx)
    for t in terms:
        acc = acc + t
    return acc


def zand(fs: list[Z3Bool], ctx: Z3Context) -> Z3Bool:
    return z3.And(*fs, z3.BoolVal(True, ctx))


def zor(fs: list[Z3Bool], ctx: Z3Context) -> Z3Bool:
    return z3.Or(*fs, z3.BoolVal(False, ctx))


def check(solver: Z3Solver) -> Z3Result:
    solver.set("timeout", TIMEOUT_MS)
    r = solver.check()
    if r == z3.unknown:
        raise Internal(f"z3 unknown: {solver.reason_unknown()}")
    return r


def mval(m: Z3Model, v: Z3Arith) -> str:
    val = m.eval(v, model_completion=True)
    return str(val.as_fraction()) if z3.is_rational_value(val) else val.sexpr()   # exact; algebraic as root-obj


# ---------------------------------------------------------------- decisions: return (holds, detail)

def decide_unique_solve(data: object, ctx: Z3Context) -> tuple[bool, str]:
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_data")
    A = qmat(obj.get("A"))
    n = len(A)
    m = len(A[0]) if n else 0
    if n == 0 or m == 0 or any(len(r) != m for r in A):
        raise Refused("malformed_matrix: A")
    xs, bs = as_list(obj.get("x")), as_list(obj.get("b"))
    if xs is None or bs is None or len(xs) != m or len(bs) != n:
        raise Refused("malformed_vector: x or b has the wrong length")
    x = [q(v) for v in xs]
    b = [q(v) for v in bs]
    y = [z3.Real(f"y{j}", ctx) for j in range(m)]
    x_fails = zor([zne(zsum([rv(A[i][j], ctx) * rv(x[j], ctx) for j in range(m)], ctx), rv(b[i], ctx))
                   for i in range(n)], ctx)
    other = zand([zeq(zsum([rv(A[i][j], ctx) * y[j] for j in range(m)], ctx), rv(b[i], ctx))
                  for i in range(n)] + [zor([zne(y[j], rv(x[j], ctx)) for j in range(m)], ctx)], ctx)
    s = z3.SolverFor("QF_LRA", ctx=ctx)
    s.add(z3.Or(x_fails, other))
    if check(s) == z3.unsat:
        return True, f"unsat: x solves A x = b and is the only solution ({n}x{m})"
    mdl = s.model()
    if z3.is_true(mdl.eval(x_fails, model_completion=True)):
        return False, "sat: the stated x does not satisfy A x = b"
    return False, "sat: a second solution y != x exists, y = [" + ", ".join(mval(mdl, v) for v in y) + "]"


def _lp_input(data: object, with_c: bool) -> tuple[list[list[Fraction]], list[Fraction], list[Fraction]]:
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_data")
    A = qmat(obj.get("A"))
    m = len(A)
    n = len(A[0]) if m else 0
    if m == 0 or n == 0 or any(len(r) != n for r in A):
        raise Refused("malformed_matrix: A")
    bs = as_list(obj.get("b"))
    if bs is None or len(bs) != m:
        raise Refused("malformed_vector: b has the wrong length")
    c: list[Fraction] = []
    if with_c:
        cs = as_list(obj.get("c"))
        if cs is None or len(cs) != n:
            raise Refused("malformed_vector: c has the wrong length")
        c = [q(v) for v in cs]
    return A, [q(v) for v in bs], c


def _lp_terms(A: list[list[Fraction]], b: list[Fraction], c: list[Fraction], ctx: Z3Context,
              tag: str) -> tuple[list[Z3Arith], Z3Bool, Z3Arith]:
    """Fresh variables x, the constraint set {A x <= b, x >= 0}, and the objective c.x."""
    n = len(A[0])
    x = [z3.Real(f"{tag}{j}", ctx) for j in range(n)]
    feas = zand([zsum([rv(A[i][j], ctx) * x[j] for j in range(n)], ctx) <= rv(b[i], ctx) for i in range(len(A))]
                + [x[j] >= 0 for j in range(n)], ctx)
    obj = zsum([rv(c[j], ctx) * x[j] for j in range(n)], ctx) if c else rv(Fraction(0), ctx)
    return x, feas, obj


def decide_lp_optimal(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """max {c.x : A x <= b, x >= 0} = v, as two QF_LRA queries: some feasible x has c.x = v (sat),
    and no feasible x has c.x > v (unsat). The witnesses x and y are never read."""
    A, b, c = _lp_input(data, True)
    obj_d = as_dict(data)
    assert obj_d is not None
    v = q(obj_d.get("v"))
    _, feas, obj = _lp_terms(A, b, c, ctx, "x")
    s = z3.SolverFor("QF_LRA", ctx=ctx)
    s.add(feas, zeq(obj, rv(v, ctx)))
    if check(s) != z3.sat:
        return False, f"unsat: no feasible x attains c.x = {v}"
    s2 = z3.SolverFor("QF_LRA", ctx=ctx)
    s2.add(feas, obj > rv(v, ctx))
    if check(s2) == z3.unsat:
        return True, f"sat then unsat: {v} is attained and nothing feasible exceeds it ({len(A)}x{len(A[0])})"
    return False, f"sat: a feasible x has c.x > {v}, so {v} is not the maximum"


def decide_lp_infeasible(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """{x >= 0 : A x <= b} is empty: unsat. The Farkas vector y is never read."""
    A, b, _ = _lp_input(data, False)
    _, feas, _ = _lp_terms(A, b, [], ctx, "x")
    s = z3.SolverFor("QF_LRA", ctx=ctx)
    s.add(feas)
    if check(s) == z3.unsat:
        return True, f"unsat: no x >= 0 satisfies A x <= b ({len(A)}x{len(A[0])})"
    return False, "sat: a feasible point exists"


def decide_lp_unbounded(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """The claim as stated, quantifiers included: for every M some feasible x has c.x > M. Z3 gets the
    negation, exists M such that every feasible x has c.x <= M, in linear real arithmetic with
    quantifiers (decided by quantifier elimination). unsat = claim holds. x and r are never read."""
    A, b, c = _lp_input(data, True)
    x, feas, obj = _lp_terms(A, b, c, ctx, "x")
    M = z3.Real("M", ctx)
    s = z3.Solver(ctx=ctx)
    s.add(z3.ForAll(x, z3.Implies(feas, obj <= M)))
    r = check(s)
    if r == z3.unsat:
        return True, f"unsat: no bound M holds over the feasible set ({len(A)}x{len(A[0])})"
    return False, "sat: some M bounds c.x on every feasible point (or the program is infeasible)"


# ---------------------------------------------------------------- finite games (F2)
# Profiles are enumerated with itertools.product, player 0 most significant: the order of the payoff tables.
# A pure choice (a profile, or a deviation) is a set of one-hot Boolean variables, so "there is a profile
# such that ..." is a genuine existential for Z3, not a loop in Python.

def _game_input(data: object) -> tuple[dict[object, object], list[int], list[tuple[int, ...]], list[list[Fraction]]]:
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_data")
    sl = as_list(obj.get("s"))
    if sl is None or not sl or not all(isinstance(k, int) and not isinstance(k, bool) and k >= 1 for k in sl):
        raise Refused("malformed_game: s must list positive strategy counts")
    s = [int(cast("int", k)) for k in sl]
    profs = list(itertools.product(*(range(k) for k in s)))
    u = qmat(obj.get("u"))
    if len(u) != len(s) or any(len(r) != len(profs) for r in u):
        raise Refused("malformed_game: u must have one table per player, one entry per profile")
    return obj, s, profs, u


def _pure(obj: dict[object, object], key: str, s: list[int]) -> tuple[int, ...]:
    p = as_list(obj.get(key))
    if p is None or len(p) != len(s) or not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < k
                                                 for x, k in zip(p, s)):
        raise Refused(f"malformed_profile: {key}")
    return tuple(int(cast("int", x)) for x in p)


def _onehot(name: str, k: int, ctx: Z3Context) -> tuple[list[Z3Bool], Z3Bool]:
    v = [z3.Bool(f"{name}_{t}", ctx) for t in range(k)]
    one = zand([zor(v, ctx)] + [z3.Not(z3.And(v[a], v[b])) for a in range(k) for b in range(a + 1, k)], ctx)
    return v, one


def _chosen_pay(u_i: list[Fraction], profs: list[tuple[int, ...]], pick: Callable[[tuple[int, ...]], Z3Bool],
                ctx: Z3Context) -> Z3Arith:
    """The payoff of the profile selected by the one-hot choice: sum over profiles of If(selected, u, 0)."""
    return zsum([z3.If(pick(p), rv(x, ctx), rv(Fraction(0), ctx)) for p, x in zip(profs, u_i)], ctx)


def decide_game_pure(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """p is a pure equilibrium. Negation: some (player, strategy) deviation, chosen by Z3, gains. unsat = holds."""
    obj, s, profs, u = _game_input(data)
    p = _pure(obj, "p", s)
    idx = {q_: k for k, q_ in enumerate(profs)}
    devs = [(i, a) for i in range(len(s)) for a in range(s[i])]
    d, one = _onehot("dev", len(devs), ctx)
    gain = zsum([z3.If(d[t], rv(u[i][idx[p[:i] + (a,) + p[i + 1:]]] - u[i][idx[p]], ctx), rv(Fraction(0), ctx))
                 for t, (i, a) in enumerate(devs)], ctx)
    sv = z3.Solver(ctx=ctx)
    sv.add(one, gain > 0)
    if check(sv) == z3.unsat:
        return True, f"unsat: no unilateral deviation from {list(p)} gains ({len(devs)} deviations)"
    return False, "sat: a profitable deviation exists"


def _nash_at(c: list[list[Z3Bool]], s: list[int], profs: list[tuple[int, ...]], u: list[list[Fraction]],
             ctx: Z3Context) -> Z3Bool:
    """The profile chosen by the one-hot vectors c is a pure equilibrium."""
    def sel(p: tuple[int, ...], skip: int = -1) -> Z3Bool:
        return zand([c[j][p[j]] for j in range(len(s)) if j != skip], ctx)
    conds: list[Z3Bool] = []
    for i in range(len(s)):
        here = _chosen_pay(u[i], profs, sel, ctx)
        for a in range(s[i]):
            there = zsum([z3.If(sel(p, i), rv(x, ctx), rv(Fraction(0), ctx)) for p, x in zip(profs, u[i]) if p[i] == a], ctx)
            conds.append(there <= here)
    return zand(conds, ctx)


def decide_game_no_pure(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """No pure equilibrium exists. Z3 searches for a profile (one-hot per player) that is one. unsat = holds."""
    _, s, profs, u = _game_input(data)
    sv = z3.Solver(ctx=ctx)
    c: list[list[Z3Bool]] = []
    for i, k in enumerate(s):
        v, one = _onehot(f"c{i}", k, ctx)
        c.append(v)
        sv.add(one)
    sv.add(_nash_at(c, s, profs, u, ctx))
    if check(sv) == z3.unsat:
        return True, f"unsat: none of the {len(profs)} profiles is a pure equilibrium"
    mdl = sv.model()
    found = [next(t for t in range(k) if z3.is_true(mdl.eval(c[i][t], model_completion=True))) for i, k in enumerate(s)]
    return False, f"sat: {found} is a pure equilibrium"


def _mixed_in(obj: dict[object, object], s: list[int]) -> list[list[Fraction]]:
    rows = as_list(obj.get("sigma"))
    if rows is None or len(rows) != len(s):
        raise Refused("malformed_profile: sigma")
    out: list[list[Fraction]] = []
    for r, k in zip(rows, s):
        rl = as_list(r)
        if rl is None or len(rl) != k:
            raise Refused("malformed_profile: sigma row")
        out.append([q(v) for v in rl])
    return out


def _decide_eps(data: object, ctx: Z3Context, eps: Fraction) -> tuple[bool, str]:
    """sigma is a mixed profile and no player gains more than eps by switching to ANY mixture tau (real
    variables, not only pure strategies). Negation: some player and some tau gain more. unsat = holds."""
    obj, s, profs, u = _game_input(data)
    sig = _mixed_in(obj, s)
    if any(x < 0 for r in sig for x in r) or any(sum(r) != 1 for r in sig):
        return False, "sigma is not a probability profile"
    def weight(p: tuple[int, ...], skip: int) -> Fraction:
        w = Fraction(1)
        for j, x in enumerate(p):
            if j != skip:
                w *= sig[j][x]
        return w
    alts: list[Z3Bool] = []
    for i in range(len(s)):
        base = sum((weight(p, -1) * u[i][k] for k, p in enumerate(profs)), Fraction(0))
        tau = [z3.Real(f"tau{i}_{a}", ctx) for a in range(s[i])]
        dev = zsum([tau[p[i]] * rv(weight(p, i) * u[i][k], ctx) for k, p in enumerate(profs)], ctx)
        alts.append(zand([t >= 0 for t in tau] + [zeq(zsum(tau, ctx), 1), dev > rv(base + eps, ctx)], ctx))
    sv = z3.SolverFor("QF_LRA", ctx=ctx)
    sv.add(zor(alts, ctx))
    if check(sv) == z3.unsat:
        return True, f"unsat: no mixed deviation gains more than {eps}"
    return False, f"sat: some player gains more than {eps} by a mixed deviation"


def decide_game_mixed(data: object, ctx: Z3Context) -> tuple[bool, str]:
    return _decide_eps(data, ctx, Fraction(0))


def decide_game_eps(data: object, ctx: Z3Context) -> tuple[bool, str]:
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_data")
    eps = q(obj.get("eps"))
    if eps < 0:
        raise Refused("malformed_value: eps < 0")
    return _decide_eps(data, ctx, eps)


def _dominance_query(data: object, ctx: Z3Context) -> tuple[Z3Solver, int, int]:
    """sat iff some mixture mu of player i's strategies does strictly better than a against every
    profile of the others. The witness (mu or beta) is never read."""
    obj, s, profs, u = _game_input(data)
    i, a = obj.get("i"), obj.get("a")
    if not (isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(s)
            and isinstance(a, int) and not isinstance(a, bool) and 0 <= a < s[i]):
        raise Refused("malformed_player: i, a")
    idx = {p: k for k, p in enumerate(profs)}
    mu = [z3.Real(f"mu{b}", ctx) for b in range(s[i])]
    conds: list[Z3Bool] = [m >= 0 for m in mu] + [zeq(zsum(mu, ctx), 1)]
    for p in profs:
        if p[i] != 0:
            continue     # one constraint per profile of the others
        mix = zsum([mu[b] * rv(u[i][idx[p[:i] + (b,) + p[i + 1:]]], ctx) for b in range(s[i])], ctx)
        conds.append(mix > rv(u[i][idx[p[:i] + (a,) + p[i + 1:]]], ctx))
    sv = z3.SolverFor("QF_LRA", ctx=ctx)
    sv.add(zand(conds, ctx))
    return sv, i, a


def decide_game_dominated(data: object, ctx: Z3Context) -> tuple[bool, str]:
    sv, i, a = _dominance_query(data, ctx)
    if check(sv) == z3.sat:
        return True, f"sat: a mixture strictly dominates strategy {a} of player {i}"
    return False, f"unsat: no mixture strictly dominates strategy {a} of player {i}"


def decide_game_undominated(data: object, ctx: Z3Context) -> tuple[bool, str]:
    sv, i, a = _dominance_query(data, ctx)
    if check(sv) == z3.unsat:
        return True, f"unsat: no mixture strictly dominates strategy {a} of player {i}"
    return False, f"sat: a mixture strictly dominates strategy {a} of player {i}"


def _pareto_query(data: object, ctx: Z3Context) -> Z3Solver:
    """sat iff some pure outcome (one-hot per player) Pareto-dominates p. The witness q is never read."""
    obj, s, profs, u = _game_input(data)
    p = _pure(obj, "p", s)
    idx = {q_: k for k, q_ in enumerate(profs)}
    sv = z3.Solver(ctx=ctx)
    c: list[list[Z3Bool]] = []
    for j, k in enumerate(s):
        v, one = _onehot(f"q{j}", k, ctx)
        c.append(v)
        sv.add(one)
    def sel(r: tuple[int, ...]) -> Z3Bool:
        return zand([c[j][r[j]] for j in range(len(s))], ctx)
    pays = [_chosen_pay(u[i], profs, sel, ctx) for i in range(len(s))]
    sv.add(zand([rv(u[i][idx[p]], ctx) <= pays[i] for i in range(len(s))], ctx),
           zor([pays[i] > rv(u[i][idx[p]], ctx) for i in range(len(s))], ctx))
    return sv


def decide_game_pareto_efficient(data: object, ctx: Z3Context) -> tuple[bool, str]:
    if check(_pareto_query(data, ctx)) == z3.unsat:
        return True, "unsat: no outcome Pareto-dominates p"
    return False, "sat: some outcome Pareto-dominates p"


def decide_game_pareto_dominated(data: object, ctx: Z3Context) -> tuple[bool, str]:
    if check(_pareto_query(data, ctx)) == z3.sat:
        return True, "sat: some outcome Pareto-dominates p"
    return False, "unsat: p is Pareto efficient"


def decide_game_correlated_query(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """(is pi a correlated equilibrium, reason). Negation: Z3 picks one (player, recommendation, switch)
    triple, one-hot, whose summed gain is positive. unsat (and pi a distribution) = it is one."""
    obj, s, profs, u = _game_input(data)
    pl = as_list(obj.get("pi"))
    if pl is None or len(pl) != len(profs):
        raise Refused("malformed_profile: pi")
    pi = [q(v) for v in pl]
    if any(x < 0 for x in pi) or sum(pi) != 1:
        return False, "pi is not a distribution"
    idx = {p_: k for k, p_ in enumerate(profs)}
    trip = [(i, a, b) for i in range(len(s)) for a in range(s[i]) for b in range(s[i]) if a != b]
    if not trip:
        return True, "no player has a second strategy"
    d, one = _onehot("rec", len(trip), ctx)
    gains: list[Z3Arith] = []
    for t, (i, a, b) in enumerate(trip):
        g = sum((pi[k] * (u[i][idx[p_[:i] + (b,) + p_[i + 1:]]] - u[i][k]) for k, p_ in enumerate(profs) if p_[i] == a),
                Fraction(0))
        gains.append(z3.If(d[t], rv(g, ctx), rv(Fraction(0), ctx)))
    sv = z3.Solver(ctx=ctx)
    sv.add(one, zsum(gains, ctx) > 0)
    if check(sv) == z3.unsat:
        return True, f"unsat: no switch from a recommendation gains ({len(trip)} incentive constraints)"
    return False, "sat: some recommendation is worth deviating from"


def decide_game_correlated(data: object, ctx: Z3Context) -> tuple[bool, str]:
    return decide_game_correlated_query(data, ctx)


def decide_game_not_correlated(data: object, ctx: Z3Context) -> tuple[bool, str]:
    holds, why = decide_game_correlated_query(data, ctx)
    return not holds, why


def decide_game_zero_sum_value(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """v is the value, decided WITHOUT sigma: some real row mixture x keeps player 0 at least v against every
    column, and some real column mixture y holds player 0 to at most v against every row (both sat)."""
    obj, s, profs, u = _game_input(data)
    if len(s) != 2:
        raise Refused("malformed_game: a zero-sum value needs two players")
    if any(u[1][k] != -u[0][k] for k in range(len(profs))):
        return False, "not zero-sum"
    v = q(obj.get("v"))
    A = [[u[0][r * s[1] + c] for c in range(s[1])] for r in range(s[0])]
    x = [z3.Real(f"x{r}", ctx) for r in range(s[0])]
    y = [z3.Real(f"y{c}", ctx) for c in range(s[1])]
    lo = z3.SolverFor("QF_LRA", ctx=ctx)
    lo.add(zand([t >= 0 for t in x] + [zeq(zsum(x, ctx), 1)] +
                [zsum([x[r] * rv(A[r][c], ctx) for r in range(s[0])], ctx) >= rv(v, ctx) for c in range(s[1])], ctx))
    hi = z3.SolverFor("QF_LRA", ctx=ctx)
    hi.add(zand([t >= 0 for t in y] + [zeq(zsum(y, ctx), 1)] +
                [zsum([y[c] * rv(A[r][c], ctx) for c in range(s[1])], ctx) <= rv(v, ctx) for r in range(s[0])], ctx))
    a, b = check(lo) == z3.sat, check(hi) == z3.sat
    if a and b:
        return True, f"sat twice: player 0 can guarantee {v} and player 1 can hold it to {v}"
    return False, f"guarantee {'found' if a else 'missing'}, hold {'found' if b else 'missing'}"


def _interval_query(data: object, ctx: Z3Context) -> tuple[Z3Solver, Z3Bool, Z3Bool, bool]:
    """Real payoffs w (every entry) constrained to the box; returns (solver with the box, 'p is an
    equilibrium of w', its negation, box non-empty). The witnesses u_yes, u_no are never read."""
    obj, s, profs, lo = _game_input({**(as_dict(data) or {}), "u": (as_dict(data) or {}).get("lo")})
    hi = qmat(obj.get("hi"))
    if len(hi) != len(s) or any(len(r) != len(profs) for r in hi):
        raise Refused("malformed_game: hi must match lo")
    p = _pure(obj, "p", s)
    idx = {p_: k for k, p_ in enumerate(profs)}
    w = [[z3.Real(f"w{i}_{k}", ctx) for k in range(len(profs))] for i in range(len(s))]
    sv = z3.SolverFor("QF_LRA", ctx=ctx)
    sv.add(zand([rv(lo[i][k], ctx) <= w[i][k] for i in range(len(s)) for k in range(len(profs))] +
                [w[i][k] <= rv(hi[i][k], ctx) for i in range(len(s)) for k in range(len(profs))], ctx))
    nonempty = check(sv) == z3.sat
    nash = zand([w[i][idx[p[:i] + (a,) + p[i + 1:]]] <= w[i][idx[p]] for i in range(len(s)) for a in range(s[i])], ctx)
    return sv, nash, z3.Not(nash), nonempty


def decide_game_interval_accept(data: object, ctx: Z3Context) -> tuple[bool, str]:
    sv, _, notnash, nonempty = _interval_query(data, ctx)
    if not nonempty:
        return False, "the box is empty"
    sv.add(notnash)
    if check(sv) == z3.unsat:
        return True, "unsat: no payoff table in the box breaks the equilibrium"
    return False, "sat: some payoff table in the box breaks it"


def decide_game_interval_reject(data: object, ctx: Z3Context) -> tuple[bool, str]:
    sv, nash, _, nonempty = _interval_query(data, ctx)
    if not nonempty:
        return False, "the box is empty"
    sv.add(nash)
    if check(sv) == z3.unsat:
        return True, "unsat: no payoff table in the box makes p an equilibrium"
    return False, "sat: some payoff table in the box makes p an equilibrium"


def decide_game_interval_abstain(data: object, ctx: Z3Context) -> tuple[bool, str]:
    sv, nash, _, nonempty = _interval_query(data, ctx)
    sv2, _, notnash2, _ = _interval_query(data, ctx)
    sv.add(nash)
    sv2.add(notnash2)
    a, b = check(sv) == z3.sat, check(sv2) == z3.sat
    if nonempty and a and b:
        return True, "sat twice: the box holds a table with p an equilibrium and one without"
    return False, f"equilibrium table {'found' if a else 'missing'}, non-equilibrium table {'found' if b else 'missing'}"


# ---- F4 moderation (lean/Custodes/Inference/Moderation.lean): Q.mod_conditional, Q.mod_contrast.
# A response g on the points 0..n-1 is a vector of nonnegative reals; it is admissible when it agrees with the
# observations and g(u) <= g(v) + d(v, u) for every finite distance. Z3 decides the VERDICT from the data
# (existence of admissible responses on each side of tau, QF_LRA); the reported bounds L, U are never read
# (a bound corruption is caught by the kernel and by check_moderation.py, not here). Real-valued responses
# suffice: an admissible [0, inf]-valued response capped at a large constant stays admissible.

ModStratum = tuple[list[list[Fraction | None]], list[int], list[Fraction]]


def _mod_ext(v: object) -> Fraction | None:
    return None if v == "inf" else q(v)


def _mod_stratum(v: object, n: int) -> ModStratum:
    obj = as_dict(v)
    if obj is None:
        raise Refused("malformed_stratum: not an object")
    rows = json_rows(obj.get("d"))
    if len(rows) != n or any(len(r) != n for r in rows):
        raise Refused("malformed_stratum: d is not n x n")
    d = [[_mod_ext(e) for e in r] for r in rows]
    pts_l, vals_l = as_list(obj.get("pts")), as_list(obj.get("vals"))
    if pts_l is None or vals_l is None or not 1 <= len(pts_l) == len(vals_l):
        raise Refused("malformed_stratum: pts and vals")
    pts: list[int] = []
    for p in pts_l:
        if isinstance(p, bool) or not isinstance(p, int) or not 0 <= p < n:
            raise Refused(f"malformed_stratum: point {p!r} out of range")
        pts.append(p)
    return d, pts, [q(x) for x in vals_l]


def _mod_input(data: object) -> tuple[dict[object, object], int, int, Fraction, list[ModStratum]]:
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_moderation: data")
    n, x = obj.get("n"), obj.get("x")
    if not (isinstance(n, int) and isinstance(x, int) and not isinstance(n, bool) and 1 <= n and 0 <= x < n):
        raise Refused("malformed_moderation: n or x")
    raw = as_list(obj.get("strata")) if "strata" in obj else [obj.get("stratum")]
    if raw is None:
        raise Refused("malformed_moderation: strata")
    return obj, n, x, q(obj.get("tau")), [_mod_stratum(s, n) for s in raw]


def _mod_metric_ok(d: list[list[Fraction | None]]) -> bool:
    """Lawvere metric, exactly: zero diagonal, nonnegative, triangle in [0, inf] (None is infinity)."""
    n = len(d)

    def le(a: Fraction | None, b: Fraction | None) -> bool:
        return b is None or (a is not None and a <= b)

    def plus(a: Fraction | None, b: Fraction | None) -> Fraction | None:
        return None if a is None or b is None else a + b
    return (all(d[u][u] == 0 for u in range(n)) and all(e is None or e >= 0 for r in d for e in r)
            and all(le(d[u][w], plus(d[u][v], d[v][w])) for u in range(n) for v in range(n) for w in range(n)))


def _mod_admissible(st: ModStratum, g: list[Z3Arith], ctx: Z3Context) -> Z3Bool:
    d, pts, vals = st
    n = len(d)
    return zand([gu >= 0 for gu in g] +
                [g[u] <= g[v] + rv(e, ctx) for u in range(n) for v in range(n) if (e := d[v][u]) is not None] +
                [zeq(g[p], rv(f, ctx)) for p, f in zip(pts, vals)], ctx)


def _mod_sat(fs: list[Z3Bool], ctx: Z3Context) -> bool:
    sv = z3.SolverFor("QF_LRA", ctx=ctx)
    sv.add(zand(fs, ctx))
    return check(sv) == z3.sat


def _mod_verdict(data: object, ctx: Z3Context) -> tuple[str, str]:
    """The verdict the data force, or ("none", why) when the claim's preconditions fail."""
    _, n, x, tau, strata = _mod_input(data)
    if tau < 0:
        return "none", "tau is negative"
    for k, st in enumerate(strata):
        if not _mod_metric_ok(st[0]):
            return "none", f"stratum {k}: the distances are not a Lawvere metric"
        if any(f < 0 for f in st[2]):
            return "none", f"stratum {k}: a negative observed value"
    gs = [[z3.Real(f"g{k}_{u}", ctx) for u in range(n)] for k in range(len(strata))]
    adm = [_mod_admissible(st, g, ctx) for st, g in zip(strata, gs)]
    for k, a in enumerate(adm):
        if not _mod_sat([a], ctx):
            return "none", f"stratum {k}: no admissible response (inconsistent data)"
    t = rv(tau, ctx)
    if len(strata) == 1:
        below = _mod_sat([adm[0], gs[0][x] <= t], ctx)
        above = _mod_sat([adm[0], gs[0][x] >= t], ctx)
    elif len(strata) == 2:
        below = _mod_sat([adm[0], adm[1], gs[0][x] <= gs[1][x] + t], ctx)
        above = _mod_sat([adm[0], adm[1], gs[1][x] + t <= gs[0][x]], ctx)
    else:
        raise Refused("malformed_moderation: one stratum or two")
    v = "abstain" if below and above else "accept" if above else "reject"
    return v, f"a response at or below the threshold {'exists' if below else 'does not exist'}, at or above " \
              f"{'exists' if above else 'does not exist'}"


def decide_mod(data: object, ctx: Z3Context) -> tuple[bool, str]:
    obj = as_dict(data) or {}
    claimed = obj.get("verdict")
    if claimed not in ("accept", "reject", "abstain"):
        raise Refused(f"malformed_moderation: verdict {claimed!r}")
    got, why = _mod_verdict(data, ctx)
    if got == claimed:
        return True, f"{got}: {why}"
    return False, f"claimed {claimed}, the data force {got}: {why}"


# ---- F3 collective decision (lean/Custodes/Social/Voting.lean): Q.vote_* (v0.1.8.1 step 9).
# The profile is data: every ballot must be a ranking of the n alternatives (the certificate's own
# precondition, which every checker enforces; anything else is REFUSED as outside this family's domain). Scores
# and margins are Z3 sums of per-ballot constants. Existence questions are one-hot choices: a Condorcet winner,
# an alternative breaking the stated winner set, a misreport as a permutation matrix whose outcome under the
# rule (first maximiser of the tie-break order) the voter strictly prefers. Witnesses (defeaters, misreport,
# Borda scores) are never read.

VOTE_RULES = ("plurality", "borda", "copeland", "dictator")


def _vote_ranking(v: object, n: int) -> list[int] | None:
    lst = as_list(v)
    if lst is None or len(lst) != n or not all(isinstance(a, int) and not isinstance(a, bool) for a in lst):
        return None
    out = [int(cast("int", a)) for a in lst]
    return out if sorted(out) == list(range(n)) else None


def _vote_input(data: object) -> tuple[dict[object, object], int, list[list[int]]]:
    """(data, n, the expanded profile as position tables: pos[v][a] = rank of a in voter v's ballot)."""
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_data")
    n = obj.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 6:
        raise Refused("malformed_profile: n must be an integer in [1, 6]")
    bl = as_list(obj.get("ballots"))
    if bl is None:
        raise Refused("malformed_profile: ballots")
    cl = as_list(obj.get("counts")) if "counts" in obj else [1] * len(bl)
    if cl is None or len(cl) != len(bl) or not all(isinstance(c, int) and not isinstance(c, bool) and c >= 0
                                                    for c in cl):
        raise Refused("malformed_profile: counts")
    pos: list[list[int]] = []
    for k, (b, c) in enumerate(zip(bl, cl)):
        r = _vote_ranking(b, n)
        if r is None:
            raise Refused(f"malformed_profile: ballot {k} is not a ranking of the {n} alternatives")
        p = [0] * n
        for rank, a in enumerate(r):
            p[a] = rank
        pos += [p] * int(cast("int", c))
    return obj, n, pos


def _vote_alt(obj: dict[object, object], key: str, n: int) -> int:
    v = obj.get(key)
    if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v < n:
        raise Refused(f"malformed_voting: {key} is not an alternative")
    return v


def _vote_margin(pos: list[list[int]], a: int, b: int, ctx: Z3Context) -> Z3Arith:
    """sum over voters of +1 (a above b), -1 (b above a), 0 (a = b)."""
    return zsum([rv(Fraction((p[a] < p[b]) - (p[b] < p[a])), ctx) for p in pos], ctx)


def _vote_scores(rule: str, j: int, pos: list[list[int]], n: int, ctx: Z3Context) -> list[Z3Arith]:
    zero, one = rv(Fraction(0), ctx), rv(Fraction(1), ctx)
    if rule == "plurality":
        return [zsum([one if p[a] == 0 else zero for p in pos], ctx) for a in range(n)]
    if rule == "borda":
        return [zsum([rv(Fraction(n - 1 - p[a]), ctx) for p in pos], ctx) for a in range(n)]
    if rule == "copeland":
        out: list[Z3Arith] = []
        for a in range(n):
            ms = [_vote_margin(pos, a, b, ctx) for b in range(n) if b != a]
            out.append(zsum([z3.If(m > 0, one, zero) - z3.If(m < 0, one, zero) for m in ms], ctx))
        return out
    if rule == "dictator":
        return [one if j < len(pos) and pos[j][a] == 0 else zero for a in range(n)]
    raise Refused(f"malformed_voting: rule {rule!r}")


def decide_vote_condorcet(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """x is a Condorcet winner. Negation: Z3 picks y != x with margin(x, y) <= 0. unsat = holds."""
    obj, n, pos = _vote_input(data)
    x = _vote_alt(obj, "x", n)
    ys = [y for y in range(n) if y != x]
    if not ys:
        return True, "one alternative: it beats every other vacuously"
    c, one = _onehot("y", len(ys), ctx)
    sv = z3.Solver(ctx=ctx)
    sv.add(one, zsum([z3.If(c[k], _vote_margin(pos, x, y, ctx), rv(Fraction(0), ctx)) for k, y in enumerate(ys)],
                     ctx) <= 0)
    if check(sv) == z3.unsat:
        return True, f"unsat: {x} beats every other alternative by a strict majority"
    return False, f"sat: some alternative beats or ties {x}"


def decide_vote_no_condorcet(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """No Condorcet winner. Z3 searches for one (one-hot over the alternatives). unsat = holds."""
    _, n, pos = _vote_input(data)
    c, one = _onehot("x", n, ctx)
    sv = z3.Solver(ctx=ctx)
    sv.add(one)
    for a in range(n):
        sv.add(z3.Implies(c[a], zand([_vote_margin(pos, a, b, ctx) > 0 for b in range(n) if b != a], ctx)))
    if check(sv) == z3.unsat:
        return True, f"unsat: none of the {n} alternatives beats all others"
    mdl = sv.model()
    w = next(a for a in range(n) if z3.is_true(mdl.eval(c[a], model_completion=True)))
    return False, f"sat: {w} is a Condorcet winner"


def decide_vote_winners(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """W is exactly the winner set of the rule named by the spec. Negation: Z3 picks z with (z in W and some y
    scores more) or (z not in W and nothing scores more). unsat = holds. Borda's `scores` field is not read."""
    obj, n, pos = _vote_input(data)
    rule = str(obj.get("_rule"))
    wl = as_list(obj.get("winners"))
    if wl is None or not all(isinstance(a, int) and not isinstance(a, bool) and 0 <= a < n for a in wl) \
            or len(set(cast("list[int]", wl))) != len(wl):
        raise Refused("malformed_voting: winners must be distinct alternatives")
    W = set(cast("list[int]", wl))
    s = _vote_scores(rule, 0, pos, n, ctx)
    cz, one_z = _onehot("z", n, ctx)
    cy, one_y = _onehot("y", n, ctx)
    zero = rv(Fraction(0), ctx)
    sz = zsum([z3.If(cz[a], s[a], zero) for a in range(n)], ctx)
    sy = zsum([z3.If(cy[a], s[a], zero) for a in range(n)], ctx)
    in_w = zor([cz[a] for a in W], ctx)
    sv = z3.Solver(ctx=ctx)
    sv.add(one_z, one_y, z3.Or(z3.And(in_w, sy > sz), z3.And(z3.Not(in_w), zand([t <= sz for t in s], ctx))))
    if check(sv) == z3.unsat:
        return True, f"unsat: {sorted(W)} is exactly the set of {rule} maximisers"
    return False, f"sat: {sorted(W)} is not the {rule} winner set"


def _vote_first_max(s: list[Z3Arith], order: list[int], ctx: Z3Context) -> list[Z3Bool]:
    """outcome = order[k]: order[k] maximises s and no earlier entry of the order does."""
    is_max = [zand([t <= s[a] for t in s], ctx) for a in order]
    return [zand([is_max[k]] + [z3.Not(is_max[m]) for m in range(k)], ctx) for k in range(len(order))]


def decide_vote_manipulation(data: object, ctx: Z3Context) -> tuple[bool | None, str]:
    """Is there a misreport (an n x n permutation matrix chosen by Z3) whose outcome the voter strictly prefers
    to the sincere outcome? Returns (True: sat, False: unsat, None: the voter does not exist, so neither
    manipulation claim holds; why). The misreport field is never read."""
    obj, n, pos = _vote_input(data)
    rule = obj.get("rule")
    if not isinstance(rule, str) or rule not in VOTE_RULES or (rule == "dictator") != ("dictator" in obj):
        raise Refused("malformed_voting: rule")
    j = obj.get("dictator", 0)
    if not isinstance(j, int) or isinstance(j, bool) or j < 0:
        raise Refused("malformed_voting: dictator")
    order = _vote_ranking(obj.get("tiebreak"), n)
    if order is None:
        raise Refused("malformed_voting: the tie-break order is not a ranking of the alternatives")
    i = obj.get("voter")
    if not isinstance(i, int) or isinstance(i, bool) or i < 0:
        raise Refused("malformed_voting: voter")
    if i >= len(pos):
        return None, f"voter {i} does not exist ({len(pos)} voters): neither manipulation claim holds"
    zero, one = rv(Fraction(0), ctx), rv(Fraction(1), ctx)
    others = pos[:i] + pos[i + 1:]
    p = [[z3.Bool(f"p_{k}_{a}", ctx) for a in range(n)] for k in range(n)]   # position k holds alternative a
    sv = z3.Solver(ctx=ctx)
    for k in range(n):
        sv.add(_onehot_constraint([p[k][a] for a in range(n)], ctx))
    for a in range(n):
        sv.add(_onehot_constraint([p[k][a] for k in range(n)], ctx))

    def at(k: int, a: int) -> Z3Arith:
        return z3.If(p[k][a], one, zero)

    new: list[Z3Arith]
    if rule == "plurality":
        base = _vote_scores("plurality", 0, others, n, ctx)
        new = [base[a] + at(0, a) for a in range(n)]
    elif rule == "borda":
        base = _vote_scores("borda", 0, others, n, ctx)
        new = [base[a] + zsum([rv(Fraction(n - 1 - k), ctx) * at(k, a) for k in range(n)], ctx) for a in range(n)]
    elif rule == "copeland":
        new = []
        for a in range(n):
            terms: list[Z3Arith] = []
            for b in range(n):
                if b == a:
                    continue
                above = zor([z3.And(p[k][a], p[m][b]) for k in range(n) for m in range(k + 1, n)], ctx)
                mg = _vote_margin(others, a, b, ctx) + z3.If(above, one, -one)
                terms.append(z3.If(mg > 0, one, zero) - z3.If(mg < 0, one, zero))
            new.append(zsum(terms, ctx))
    else:   # dictator j: the misreport matters only when the voter is the dictator
        new = [at(0, a) for a in range(n)] if j == i else _vote_scores("dictator", j, pos, n, ctx)
    old = _vote_scores(rule, j, pos, n, ctx)
    out_new, out_old = _vote_first_max(new, order, ctx), _vote_first_max(old, order, ctx)
    me = pos[i]
    sv.add(zor([z3.And(out_new[k], out_old[m]) for k in range(n) for m in range(n)
                if me[order[k]] < me[order[m]]], ctx))
    if check(sv) == z3.sat:
        mdl = sv.model()
        lie = [next(a for a in range(n) if z3.is_true(mdl.eval(p[k][a], model_completion=True))) for k in range(n)]
        return True, f"sat: voter {i} gains by reporting {lie}"
    return False, f"unsat: no ranking voter {i} reports gives an outcome voter {i} prefers"


def _onehot_constraint(v: list[Z3Bool], ctx: Z3Context) -> Z3Bool:
    return zand([zor(v, ctx)] + [z3.Not(z3.And(v[a], v[b])) for a in range(len(v)) for b in range(a + 1, len(v))],
                ctx)


def decide_vote_manipulable(data: object, ctx: Z3Context) -> tuple[bool, str]:
    gain, why = decide_vote_manipulation(data, ctx)
    return gain is True, why


def decide_vote_not_manipulable(data: object, ctx: Z3Context) -> tuple[bool, str]:
    gain, why = decide_vote_manipulation(data, ctx)
    return gain is False, why


def _vote_rule_of(spec: str) -> Callable[[object, Z3Context], tuple[bool, str]]:
    """The winner-set decider with the rule named by the spec id (passed inside a copy of the data)."""
    rule = spec.removeprefix("Q.vote_")

    def run(data: object, ctx: Z3Context) -> tuple[bool, str]:
        obj = as_dict(data)
        if obj is None:
            raise Refused("malformed_data")
        return decide_vote_winners({**obj, "_rule": rule}, ctx)
    return run
# ---- Marginal problems (lean/Custodes/Inference/MarginalBounds.lean): Q.marg_*. The Frechet class is every
# real joint p >= 0 with total mass one matching every table; joint cells are assignments in mixed radix,
# variable 0 fastest, and each scope's cells are read in mixed radix in its listed order. Z3 decides each
# claim from the tables and the target (QF_LRA): a bound u is sharp iff some member has c.p = u (sat) and none
# has c.p > u (unsat); the verdict from the existence of members on each side of tau; non-identification from
# two members with different targets; no joint from the class alone (unsat). The witnesses (y, p_star, p,
# p_prime) are never read; a witness-only corruption is caught by the kernel and check_marginal.py.

MargInput = tuple[dict[object, object], list[list[int]], list[Fraction]]


def _marg_input(data: object) -> MargInput:
    """(data, M as 0/1 rows, q), the scope rows built here from their meaning."""
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_marginal: data")
    ar_l, sc_l, tb_l = as_list(obj.get("vars")), as_list(obj.get("scopes")), as_list(obj.get("tables"))
    if ar_l is None or sc_l is None or tb_l is None or len(sc_l) != len(tb_l) or not sc_l:
        raise Refused("malformed_marginal: vars, scopes, tables")
    if any(isinstance(a, bool) or not isinstance(a, int) or a < 1 for a in ar_l):
        raise Refused("malformed_marginal: arities")
    ar = [int(cast(int, a)) for a in ar_l]
    ncells = 1
    for a in ar:
        ncells *= a
    if ncells > 1024:
        raise Refused("malformed_marginal: more than 1024 joint cells")
    assign = [[(g // functools.reduce(operator.mul, ar[:i], 1)) % ar[i] for i in range(len(ar))]
              for g in range(ncells)]
    M: list[list[int]] = []
    qs: list[Fraction] = []
    for S_raw, t_raw in zip(sc_l, tb_l):
        S_l, t_l = as_list(S_raw), as_list(t_raw)
        if S_l is None or t_l is None or not S_l:
            raise Refused("malformed_marginal: a scope or a table")
        S: list[int] = []
        for v in S_l:
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < len(ar) or v in S:
                raise Refused(f"malformed_marginal: scope variable {v!r}")
            S.append(v)
        size = functools.reduce(operator.mul, [ar[v] for v in S], 1)
        if len(t_l) != size:
            raise Refused("malformed_marginal: table size")
        for o in range(size):
            want: list[int] = []
            rest = o
            for v in S:
                want.append(rest % ar[v])
                rest //= ar[v]
            M.append([int(all(a[v] == w for v, w in zip(S, want))) for a in assign])
        qs.extend(q(x) for x in t_l)
    return obj, M, qs


def _marg_class(M: list[list[int]], qv: list[Fraction], tag: str, ctx: Z3Context) -> tuple[list[Z3Arith], Z3Bool]:
    p = [z3.Real(f"{tag}{j}", ctx) for j in range(len(M[0]))]
    cons = [w >= 0 for w in p] + [zeq(zsum(p, ctx), 1)]
    cons += [zeq(zsum([p[j] for j in range(len(p)) if r[j]], ctx), rv(qr, ctx)) for r, qr in zip(M, qv)]
    return p, zand(cons, ctx)


def _marg_sat(fs: list[Z3Bool], ctx: Z3Context) -> bool:
    sv = z3.SolverFor("QF_LRA", ctx=ctx)
    sv.add(zand(fs, ctx))
    return check(sv) == z3.sat


def _marg_target(obj: dict[object, object], p: list[Z3Arith], ctx: Z3Context) -> Z3Arith:
    cf_l = as_list(obj.get("c"))
    if cf_l is None or len(cf_l) != len(p):
        raise Refused("malformed_marginal: target c")
    return zsum([rv(q(x), ctx) * w for x, w in zip(cf_l, p) if q(x) != 0], ctx)


def _marg_sharp(obj: dict[object, object], M: list[list[int]], qv: list[Fraction], key: str, upper: bool,
                ctx: Z3Context) -> tuple[bool, str]:
    p, cls_ = _marg_class(M, qv, "p", ctx)
    phi, v = _marg_target(obj, p, ctx), q(obj.get(key))
    t = rv(v, ctx)
    attained = _marg_sat([cls_, zeq(phi, t)], ctx)
    beyond = _marg_sat([cls_, phi > t if upper else phi < t], ctx)
    side = "above" if upper else "below"
    return attained and not beyond, (f"{key} = {v}: a member attains it {'(sat)' if attained else '(unsat)'}, "
                                     f"one {side} it {'exists (sat)' if beyond else 'does not (unsat)'}")


def decide_marg(data: object, ctx: Z3Context, spec: str) -> tuple[bool, str]:
    obj, M, qv = _marg_input(data)
    if spec == "Q.marg_no_joint":
        _, cls_ = _marg_class(M, qv, "p", ctx)
        empty = not _marg_sat([cls_], ctx)
        return empty, "unsat: no joint matches the tables" if empty else "sat: a joint matches the tables"
    if spec == "Q.marg_upper":
        return _marg_sharp(obj, M, qv, "u", True, ctx)
    if spec == "Q.marg_lower":
        return _marg_sharp(obj, M, qv, "l", False, ctx)
    if spec == "Q.marg_nonidentified":
        p, F1 = _marg_class(M, qv, "p", ctx)
        p2, F2 = _marg_class(M, qv, "r", ctx)
        two = _marg_sat([F1, F2, zne(_marg_target(obj, p, ctx), _marg_target(obj, p2, ctx))], ctx)
        return two, "sat: two members differ on the target" if two else "unsat: the target is identified"
    claimed = obj.get("verdict")
    if claimed not in ("accept", "reject", "abstain"):
        raise Refused(f"malformed_marginal: verdict {claimed!r}")
    lo_ok, lo_why = _marg_sharp(obj, M, qv, "L", False, ctx)
    up_ok, up_why = _marg_sharp(obj, M, qv, "U", True, ctx)
    p, cls_ = _marg_class(M, qv, "p", ctx)
    if not _marg_sat([cls_], ctx):
        return False, "unsat: no joint matches the tables, so no verdict is a claim about one"
    phi, tau = _marg_target(obj, p, ctx), rv(q(obj.get("tau")), ctx)
    below, above = _marg_sat([cls_, phi <= tau], ctx), _marg_sat([cls_, phi >= tau], ctx)
    forced = "accept" if not below else "reject" if not above else "abstain"     # the class is nonempty here
    why = f"the data force {forced}; {lo_why}; {up_why}"
    return forced == claimed and lo_ok and up_ok, f"claimed {claimed}: {why}"


MARG_DECIDERS: dict[str, Callable[[object, Z3Context], tuple[bool, str]]] = {
    s: functools.partial(decide_marg, spec=s) for s in
    ("Q.marg_upper", "Q.marg_lower", "Q.marg_verdict", "Q.marg_nonidentified", "Q.marg_no_joint")}


def leading_minors_positive(S: list[list[Fraction]]) -> bool:
    """Sylvester, exact: every leading principal minor > 0 (S symmetric). Fraction elimination."""
    n = len(S)
    M = [r[:] for r in S]
    for k in range(n):
        # with all earlier leading minors > 0 no pivoting is needed: pivot k = minor_k / minor_{k-1}
        if M[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            f = M[i][k] / M[k][k]
            for j in range(k, n):
                M[i][j] -= f * M[k][j]
    return True


def decide_posdef_q(data: object, ctx: Z3Context) -> tuple[bool, str]:
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_data")
    A = qmat(obj.get("A"))
    n = square(A)
    sym = zand([zeq(rv(A[i][j], ctx), rv(A[j][i], ctx)) for i in range(n) for j in range(i + 1, n)], ctx)
    x = [z3.Real(f"x{i}", ctx) for i in range(n)]
    quad = zsum([rv(A[i][j], ctx) * x[i] * x[j] for i in range(n) for j in range(n) if A[i][j] != 0], ctx)
    s = z3.SolverFor("QF_NRA", ctx=ctx)
    s.add(z3.Or(z3.Not(sym), z3.And(zor([zne(v, 0) for v in x], ctx), quad <= 0)))
    holds = check(s) == z3.unsat
    symmetric = all(A[i][j] == A[j][i] for i in range(n) for j in range(n))
    sylv = symmetric and leading_minors_positive(A)
    if holds != sylv:
        raise Internal(f"nlsat says posdef={holds}, Sylvester says {sylv}")
    if holds:
        return True, f"unsat: symmetric and x^T A x > 0 for all x != 0 (n={n}); Sylvester agrees"
    if not symmetric:
        return False, "sat: A is not symmetric"
    mdl = s.model()
    return False, "sat: x != 0 with x^T A x <= 0, x = [" + ", ".join(mval(mdl, v) for v in x) + "]"


def decide_posdef_qi(data: object, ctx: Z3Context) -> tuple[bool, str]:
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_data")
    A = qimat(obj.get("A"))
    n = square(A)
    R = [[A[i][j][0] for j in range(n)] for i in range(n)]
    I = [[A[i][j][1] for j in range(n)] for i in range(n)]
    herm = zand([z3.And(zeq(rv(R[i][j], ctx), rv(R[j][i], ctx)), zeq(rv(I[i][j], ctx), -rv(I[j][i], ctx)))
                 for i in range(n) for j in range(i, n)], ctx)
    u = [z3.Real(f"u{i}", ctx) for i in range(n)]
    v = [z3.Real(f"v{i}", ctx) for i in range(n)]
    # Re(conj(z_i) A_ij z_j), z = u + i v, A_ij = R_ij + i I_ij, expanded algebraically
    terms: list[Z3Arith] = []
    for i in range(n):
        for j in range(n):
            r, im = rv(R[i][j], ctx), rv(I[i][j], ctx)
            terms.append(u[i] * (r * u[j] - im * v[j]) + v[i] * (r * v[j] + im * u[j]))
    quad = zsum(terms, ctx)
    s = z3.SolverFor("QF_NRA", ctx=ctx)
    s.add(z3.Or(z3.Not(herm), z3.And(zor([zne(w, 0) for w in u + v], ctx), quad <= 0)))
    holds = check(s) == z3.unsat
    hermitian = all(R[i][j] == R[j][i] and I[i][j] == -I[j][i] for i in range(n) for j in range(n))
    real_form = [[R[i][j] for j in range(n)] + [-I[i][j] for j in range(n)] for i in range(n)] + \
                [[I[i][j] for j in range(n)] + [R[i][j] for j in range(n)] for i in range(n)]
    sylv = hermitian and leading_minors_positive(real_form)
    if holds != sylv:
        raise Internal(f"nlsat says posdef={holds}, Sylvester (2n real form) says {sylv}")
    if holds:
        return True, f"unsat: Hermitian and z* A z > 0 for all z != 0 (n={n}); Sylvester agrees"
    if not hermitian:
        return False, "sat: A is not Hermitian"
    mdl = s.model()
    return False, ("sat: z != 0 with z* A z <= 0, u = [" + ", ".join(mval(mdl, w) for w in u) +
                   "], v = [" + ", ".join(mval(mdl, w) for w in v) + "]")


@dataclass
class System:
    """M q = p, q >= 0, with M = margMat k c ctxs (Marginal.lean semantics)."""
    k: int
    c: int
    ctxs: list[tuple[int, int]]
    p: list[Fraction]
    claim: str          # "infeasible" | "feasible"


def lean_bit(g: int, i: int) -> bool:
    return ((g >> i) & 1) == 1   # same as (g // 2 ** i) % 2 == 1 for every int g and i >= 0


def marg_mat(k: int, c: int, ctxs: list[tuple[int, int]]) -> list[list[int]]:
    """Row r = 4*context + outcome o (bit 0 = first variable, bit 1 = second), column g = assignment
    (bit i of g = variable i): 1 iff g restricted to the context is o. ctxs.getD default (0, 0)."""
    M: list[list[int]] = []
    for r in range(k):
        a, b = ctxs[r // 4] if r // 4 < len(ctxs) else (0, 0)
        o = r % 4
        M.append([1 if (lean_bit(g, a) == lean_bit(o, 0) and lean_bit(g, b) == lean_bit(o, 1)) else 0
                  for g in range(c)])
    return M


def decide_system(sysm: System, ctx: Z3Context) -> tuple[bool, str]:
    if len(sysm.p) != sysm.k:
        raise Refused(f"malformed_system: p has {len(sysm.p)} entries, k = {sysm.k}")
    M = marg_mat(sysm.k, sysm.c, sysm.ctxs)
    qv = [z3.Real(f"q{j}", ctx) for j in range(sysm.c)]
    s = z3.SolverFor("QF_LRA", ctx=ctx)
    s.add(*[w >= 0 for w in qv])
    for r in range(sysm.k):
        s.add(zeq(zsum([qv[j] for j in range(sysm.c) if M[r][j]], ctx), rv(sysm.p[r], ctx)))
    res = check(s)
    if res == z3.sat:
        mdl = s.model()
        qs = [mdl.eval(w, model_completion=True).as_fraction() for w in qv]
        if min(qs) < 0 or any(sum((qs[j] for j in range(sysm.c) if M[r][j]), Fraction(0)) != sysm.p[r]
                              for r in range(sysm.k)):
            raise Internal("z3 model does not satisfy M q = p, q >= 0 exactly")
        how = "sat: a global distribution exists, q = [" + ", ".join(str(t) for t in qs) + "]"
        return sysm.claim == "feasible", how
    return sysm.claim == "infeasible", f"unsat: no q >= 0 with M q = p ({sysm.k}x{sysm.c})"


# ---------------------------------------------------------------- Farkas systems from Marginal.lean

RE_CTX = re.compile(r"def (\w+) : List \(ℕ × ℕ\) := \[([^\]]*)\]")
RE_VEC = re.compile(r"def (\w+) : Fin (\d+) → ℚ :=\s*!\[([^\]]*)\]")
RE_THM = re.compile(r"theorem (\w+) : (checkFarkas|checkGlobal) \(margMat (\d+) (\d+) (\w+)\) (\w+) (\w+) = true")


def parse_marginal(path: Path) -> list[tuple[str, System]]:
    src = path.read_text()
    ctxs = {m[1]: [(int(a), int(b)) for a, b in re.findall(r"\((\d+),\s*(\d+)\)", m[2])]
            for m in RE_CTX.finditer(src)}
    vecs = {m[1]: (int(m[2]), [Fraction(t.strip().strip("()")) for t in m[3].split(",")])
            for m in RE_VEC.finditer(src)}
    out: list[tuple[str, System]] = []
    for m in RE_THM.finditer(src):
        name, kind, k, c, cname, pname = m[1], m[2], int(m[3]), int(m[4]), m[5], m[6]
        # m[7] is the witness (y or q): deliberately not looked up
        if cname not in ctxs or pname not in vecs:
            raise Internal(f"{path.name}:{name}: cannot resolve {cname} / {pname}")
        if c <= 0 or c & (c - 1):
            raise Internal(f"{path.name}:{name}: column count {c} is not 2^n")
        nvars = c.bit_length() - 1
        if any(v >= nvars for pr in ctxs[cname] for v in pr):
            raise Internal(f"{path.name}:{name}: context variable out of range for {nvars} variables")
        dim, p = vecs[pname]
        if dim != len(p) or dim != k:
            raise Internal(f"{path.name}:{name}: {pname} has {len(p)} entries, expected {k}")
        out.append((name, System(k, c, ctxs[cname], p, "infeasible" if kind == "checkFarkas" else "feasible")))
    # guard: every checkFarkas/checkGlobal theorem in the file was parsed (no silent miss)
    stated = len(re.findall(r"^theorem \w+ : check(?:Farkas|Global) ", src, flags=re.M))
    if stated != len(out) or not any(s.claim == "infeasible" for _, s in out):
        raise Internal(f"{path.name}: {stated} check theorems stated, {len(out)} parsed")
    return out


def check_marginal_trials() -> list[tuple[str, System]]:
    """The 200 seeded trials of check_marginal.py, regenerated from its recipe (source pinned by text)."""
    src = CHECK_MARGINAL.read_text()
    for needle in ("rng = random.Random(11)", "for trial in range(200):",
                   "t = F(rng.randint(0, 8), 8)", "return [t / 2, (1 - t) / 2, (1 - t) / 2, t / 2], t",
                   "pairs = [random_pair(rng) for _ in range(3)]", "TRI = [(0, 1), (1, 2), (0, 2)]",
                   "PATH = [(0, 1), (1, 2)]"):
        if needle not in src:
            raise Internal(f"check_marginal.py recipe changed: {needle!r} not found")
    rng = random.Random(11)
    out: list[tuple[str, System]] = []
    for trial in range(200):
        pairs: list[list[Fraction]] = []
        for _ in range(3):
            t = Fraction(rng.randint(0, 8), 8)
            pairs.append([t / 2, (1 - t) / 2, (1 - t) / 2, t / 2])
        p_tri = [x for pr in pairs for x in pr]
        p_path = [x for pr in pairs[:2] for x in pr]
        out.append((f"acyclic_{trial}", System(8, 8, [(0, 1), (1, 2)], p_path, "feasible")))
        out.append((f"cyclic_{trial}", System(12, 8, [(0, 1), (1, 2), (0, 2)], p_tri, "decide")))
    return out


# ---------------------------------------------------------------- items

@dataclass
class Item:
    id: str
    family: str
    kind: str                        # "genuine" | "fault"
    run: Callable[[Z3Context], tuple[bool, str]] | None
    expect: str = "confirm"          # genuine: confirm; fault: disagree | refuse
    why: str = ""
    refused: str | None = None       # set when the input was refused before Z3
    holds: bool | None = None
    detail: str = ""
    ms: float = 0.0
    ok: bool = False
    extra: dict[str, Any] = field(default_factory=dict[str, Any])


def cert_item(path: Path, iid: str, kind: str, expect: str = "confirm", why: str = "",
              cert: Any = None) -> Item:
    """Classify a certificate: in scope -> a Z3 item; otherwise refused with a named reason."""
    try:
        c = as_dict(load_json(path) if cert is None else cert)
        if c is None or c.get("schema") != "custodes.cert/1":
            raise Refused(f"not_a_certificate: schema {c.get('schema') if c is not None else None!r}")
        spec = c.get("spec_id")
        if not isinstance(spec, str) or spec not in FAMILY_OF:
            raise Refused(f"out_of_scope: spec_id {spec!r} is not a Z3 family "
                          f"(Z3 decides only {', '.join(sorted(FAMILY_OF))})")
        fam = FAMILY_OF[spec]
        data = c.get("data")
        fn = {"Q.unique_solve": decide_unique_solve, "Q.posdef": decide_posdef_q,
              "QI.posdef": decide_posdef_qi, "Q.lp_optimal": decide_lp_optimal,
              "Q.lp_infeasible": decide_lp_infeasible, "Q.lp_unbounded": decide_lp_unbounded,
              "Q.game_pure_nash": decide_game_pure, "Q.game_no_pure_nash": decide_game_no_pure,
              "Q.game_mixed_nash": decide_game_mixed, "Q.game_eps_nash": decide_game_eps,
              "Q.game_dominated": decide_game_dominated, "Q.game_undominated": decide_game_undominated,
              "Q.game_pareto_efficient": decide_game_pareto_efficient,
              "Q.game_pareto_dominated": decide_game_pareto_dominated,
              "Q.game_correlated": decide_game_correlated, "Q.game_not_correlated": decide_game_not_correlated,
              "Q.game_zero_sum_value": decide_game_zero_sum_value,
              "Q.game_interval_accept": decide_game_interval_accept,
              "Q.game_interval_reject": decide_game_interval_reject,
              "Q.game_interval_abstain": decide_game_interval_abstain,
              "Q.mod_conditional": decide_mod, "Q.mod_contrast": decide_mod,
              "Q.vote_condorcet_winner": decide_vote_condorcet, "Q.vote_no_condorcet": decide_vote_no_condorcet,
              "Q.vote_plurality": _vote_rule_of("Q.vote_plurality"), "Q.vote_borda": _vote_rule_of("Q.vote_borda"),
              "Q.vote_copeland": _vote_rule_of("Q.vote_copeland"), "Q.vote_manipulable": decide_vote_manipulable,
              "Q.vote_not_manipulable": decide_vote_not_manipulable, **MARG_DECIDERS, **IIS_DECIDERS}[spec]
        # decoded inside the worker; a malformed value raises Refused there and is reported as such
        fn_checked: Callable[[Z3Context], tuple[bool, str]] = functools.partial(fn, data)
        return Item(iid, fam, kind, fn_checked, expect, why)
    except Refused as e:
        return Item(iid, "refused", kind, None, expect, why, refused=str(e))


def system_item(iid: str, sysm: System, kind: str, expect: str = "confirm", why: str = "") -> Item:
    return Item(iid, "farkas", kind, functools.partial(decide_system, sysm), expect, why)


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def g5_generated(files: dict[str, str]) -> list[tuple[str, Any]]:
    tgt = ROOT / "targets" / "custodes.toml"
    files[rel(tgt)] = sha(tgt)
    g = toml_loads(tgt.read_text()).get("certs", {}).get("generate")
    if not g:
        return []
    code = ("import json, sys; sys.path.insert(0, 'gates'); import g5_certs; "
            f"print(json.dumps(g5_certs.generated({int(g['seed'])}, {int(g['count'])})))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise Internal(f"G5 generator failed: {r.stderr[-400:]}")
    return [(name, json.loads(json.dumps(c), parse_float=_no_float)) for name, c in json.loads(r.stdout)]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def genuine_items(files: dict[str, str]) -> list[Item]:
    items: list[Item] = []
    for d in CERT_DIRS:
        for f in sorted(d.glob("*.json")):
            c = load_json(f)
            obj = as_dict(c)
            if obj is not None and obj.get("spec_id") in FAMILY_OF:
                files[rel(f)] = sha(f)
                items.append(cert_item(f, rel(f), "genuine", cert=c))
    for name, c in g5_generated(files):
        if c.get("spec_id") in FAMILY_OF:
            items.append(cert_item(Path(name), f"g5:{name}", "genuine", cert=c))
    files[rel(MARGINAL_LEAN)] = sha(MARGINAL_LEAN)
    for name, sysm in parse_marginal(MARGINAL_LEAN):
        items.append(system_item(f"{rel(MARGINAL_LEAN)}:{name}", sysm, "genuine"))
    files[rel(CHECK_MARGINAL)] = sha(CHECK_MARGINAL)
    trials = check_marginal_trials()
    for name, sysm in trials:
        if sysm.claim == "feasible":
            items.append(system_item(f"{rel(CHECK_MARGINAL)}:{name}", sysm, "genuine"))
    cyc = [s for _, s in trials if s.claim == "decide"]
    items.append(Item(f"{rel(CHECK_MARGINAL)}:cyclic_cover_has_non_gluing", "farkas", "genuine",
                      functools.partial(decide_cyclic, cyc)))
    return items


def decide_cyclic(systems: list[System], ctx: Z3Context) -> tuple[bool, str]:
    """check_marginal claims some of its 200 cyclic families do not glue; decide each exactly."""
    bad = 0
    for s in systems:
        s2 = System(s.k, s.c, s.ctxs, s.p, "infeasible")
        holds, _ = decide_system(s2, ctx)
        bad += holds
    return bad > 0, f"{bad}/{len(systems)} cyclic families decided infeasible (unsat)"


def fault_items() -> list[Item]:
    """The planted faults. Their input files are NOT scope (Z3 is not meant to decide them as claims of
    the repo), so they never enter scope_actual.files; each fault's file and sha256 travel with its entry
    in the result's `faults` list instead."""
    man_path = FIX / "faults.toml"
    man = toml_loads(man_path.read_text())
    items: list[Item] = []
    for f in man["fault"]:
        path = (ROOT / f["file"]) if f.get("repo_path") else (FIX / f["file"])
        fid, exp, why = f["id"], f["expect"], f["why"]
        if f["kind"] == "cert":
            items.append(cert_item(path, fid, "fault", exp, why))
        elif f["kind"] == "system":
            d = load_json(path)
            sysm = System(int(d["k"]), int(d["c"]), [(int(a), int(b)) for a, b in d["ctxs"]],
                          [q(v) for v in d["p"]], d["claim"])
            items.append(system_item(fid, sysm, "fault", exp, why))
        elif f["kind"] == "lean":
            target = f["item"]
            found = [s for name, s in parse_marginal(path) if name == target]
            if len(found) != 1:
                raise Internal(f"fault {fid}: theorem {target} not found in {path.name}")
            items.append(system_item(fid, found[0], "fault", exp, why))
        else:
            raise Internal(f"fault {fid}: unknown kind {f['kind']}")
        items[-1].extra = {"file": rel(path), "sha256": sha(path)}
    # every out-of-scope certificate shipped in python/examples must be refused when passed in
    for c in sorted((ROOT / "python" / "examples").glob("*.json")):
        if load_json(c).get("spec_id") not in FAMILY_OF:
            items.append(cert_item(c, f"refuse_{c.stem}", "fault", "refuse",
                                   "an out-of-scope family passed in must be refused, not decided"))
            items[-1].extra = {"file": rel(c), "sha256": sha(c)}
    return items


# ---------------------------------------------------------------- running

def run_family(items: list[Item]) -> None:
    """One worker thread per family; one Z3 Context per thread, never shared."""
    ctx = z3.Context()
    for it in items:
        t0 = time.perf_counter()
        try:
            assert it.run is not None
            it.holds, it.detail = it.run(ctx)
        except Refused as e:
            it.refused = str(e)
        it.ms = (time.perf_counter() - t0) * 1000


def judge(it: Item) -> None:
    if it.refused is not None:
        it.ok = it.expect == "refuse"
        it.detail = f"REFUSED {it.refused}"
    elif it.expect == "confirm":
        it.ok = it.holds is True
    elif it.expect == "disagree":
        it.ok = it.holds is False
    else:                                # expected a refusal but Z3 decided it
        it.ok = False


def execute(items: list[Item]) -> float:
    t0 = time.perf_counter()
    by_fam: dict[str, list[Item]] = {}
    for it in items:
        if it.refused is None:
            by_fam.setdefault(it.family, []).append(it)
    with ThreadPoolExecutor(max_workers=min(MAX_THREADS, max(1, len(by_fam)))) as ex:
        list(ex.map(run_family, by_fam.values()))
    for it in items:
        judge(it)
    return time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--result", help="write the tool step result JSON here")
    ap.add_argument("--cert", action="append", default=[], help="decide only these certificate files")
    ap.add_argument("--verbose", action="store_true", help="print one line per item")
    args = ap.parse_args()
    if gil_enabled():
        print("ERROR the GIL is enabled after import z3 (need the free-threaded 3.14t venv)")
        return 2
    files: dict[str, str] = {}
    try:
        if args.cert:
            items: list[Item] = []
            for c in args.cert:
                p = Path(c).resolve()
                items.append(cert_item(p, rel(p), "genuine"))
                if items[-1].refused is None:   # a refused certificate was not decided: not scope
                    files[rel(p)] = sha(p)
        else:
            items = genuine_items(files) + fault_items()
        wall = execute(items)
    except Internal as e:
        print(f"ERROR {e}")
        return 2

    gen = [i for i in items if i.kind == "genuine"]
    flt = [i for i in items if i.kind == "fault"]
    for it in items:
        quiet = it.ok and it.kind == "genuine" and ":acyclic_" in it.id and not args.verbose
        if not quiet:
            tag = ("CONFIRMED" if it.kind == "genuine" else "CAUGHT") if it.ok else \
                  ("REFUTED" if it.kind == "genuine" and it.refused is None else
                   "REFUSED" if it.kind == "genuine" else "MISSED")
            print(f"{tag:9} {it.family:12} {it.id}  [{it.ms:.1f} ms]  {it.detail}")
    acyc = [i for i in gen if ":acyclic_" in i.id]
    if acyc and not args.verbose:
        print(f"CONFIRMED farkas       {rel(CHECK_MARGINAL)}:acyclic_0..{len(acyc) - 1}  "
              f"{sum(i.ok for i in acyc)}/{len(acyc)} glue (sat, model re-checked exactly)")
    npass = sum(i.ok for i in items)
    nfail = len(items) - npass
    in_scope = [i for i in gen if i.refused is None]
    fams = sorted({i.family for i in in_scope})
    gil = gil_enabled()
    print(f"families={','.join(fams)} genuine={sum(i.ok for i in gen)}/{len(gen)} "
          f"faults_caught={sum(i.ok for i in flt)}/{len(flt)} wall={wall:.2f}s threads<={MAX_THREADS} gil={gil}")
    if args.result:
        # scope: files = the files whose claims were decided (fault inputs and refused certificates are
        # not scope); items = the Farkas theorems parsed out of Marginal.lean, a short fixed list declared
        # in steps.toml, so a theorem the parser stops finding shows as narrowed scope. Every other
        # decided claim (certificates, the 200 seeded trials) is counted in coverage, not listed.
        lean_ids = [i.id for i in in_scope if i.id.startswith(rel(MARGINAL_LEAN) + ":")]
        res = {"tool": "z3", "version": metadata.version("z3-solver"),
               "command": [sys.executable] + sys.argv,
               "scope_actual": {"files": dict(sorted(files.items())), "families": fams,
                                "items": sorted(lean_ids)},
               "coverage": {"checked": sum(i.holds is not None for i in in_scope), "in_scope": len(in_scope)},
               "result": {"pass": npass, "fail": nfail, "exit": 0 if nfail == 0 else 1},
               "faults": [{"id": i.id, "caught": i.ok, "why": i.why + " | " + i.detail, **i.extra}
                          for i in flt]}
        Path(args.result).write_text(json.dumps(res, indent=1) + "\n")
    print(f"PASS={npass} FAIL={nfail}")
    return 0 if nfail == 0 and not gil else 1


# ---------------------------------------------------------------- minimal infeasibility (v0.1.8.1 step 18)
# Q.lp_iis (family lp): the listed rows of A x <= b, with x >= 0 always kept, have no common point (unsat),
# and deleting any one listed row leaves a system that has one (sat). Reads only A, b and rows; the Farkas
# vector and the deletion points are witnesses for the kernel and check_lp.py, never read here.

def _iis_rows(obj: dict[object, object], m: int) -> list[int]:
    rs = as_list(obj.get("rows"))
    if rs is None or not rs:
        raise Refused("malformed_iis: rows must be a nonempty list")
    out: list[int] = []
    for r in rs:
        if isinstance(r, bool) or not isinstance(r, int) or not 0 <= r < m:
            raise Refused(f"malformed_iis: row {r!r} is not an index of A (m = {m})")
        if out and r <= out[-1]:
            raise Refused(f"malformed_iis: rows must be strictly increasing (got {r} after {out[-1]})")
        out.append(r)
    return out


def _iis_feasible(A: list[list[Fraction]], b: list[Fraction], keep: list[int], ctx: Z3Context, tag: str) -> bool:
    _, feas, _ = _lp_terms([A[i] for i in keep] or [[Fraction(0)] * len(A[0])],
                           [b[i] for i in keep] or [Fraction(0)], [], ctx, tag)
    s = z3.SolverFor("QF_LRA", ctx=ctx)
    s.add(feas)
    return check(s) == z3.sat


def decide_lp_iis(data: object, ctx: Z3Context) -> tuple[bool, str]:
    """The listed rows are an IIS of {A x <= b, x >= 0}: unsat on the rows, sat after each one-row deletion.
    An empty remainder is the system 0 <= 0 (x >= 0 alone), which is feasible."""
    A, b, _ = _lp_input(data, False)
    obj = as_dict(data)
    assert obj is not None
    rows = _iis_rows(obj, len(A))
    if _iis_feasible(A, b, rows, ctx, "x"):
        return False, f"sat: rows {rows} have a common point with x >= 0, so they are not infeasible"
    for r in rows:
        if not _iis_feasible(A, b, [i for i in rows if i != r], ctx, f"d{r}_"):
            return False, f"unsat after deleting row {r}: rows {rows} are infeasible but not minimal"
    return True, (f"unsat on rows {rows}, sat after each of the {len(rows)} one-row deletions "
                  f"({len(A)}x{len(A[0])})")


IIS_DECIDERS: dict[str, Callable[[object, Z3Context], tuple[bool, str]]] = {"Q.lp_iis": decide_lp_iis}
CERT_DIRS.append(ROOT / "python" / "corpus" / "iis")
FAMILY_OF.update({"Q.lp_iis": "lp"})
# ---- F3b Boolean certificates, field B (v0.1.8.1 step 14): family sat. Z3 decides the CNF from scratch (unsat = the
# claim holds), never reading the LRAT, so an LRAT-only corruption is caught by the kernel and python/check_sat.py,
# not here. B.sat_unsat carries its CNF. B.arrow_base does not (Lean generates it, decision 2): Z3 decides the DIMACS
# file the pinned producer was given, copied in python/corpus/sat/src/ and pinned here by sha256 (ArrowDimacs.file_eq
# proves the three-voter file equal to arrowCNF 3 3); an instance with no pinned file is REFUSED. Appended block: the
# deciders join the dispatch table through MARG_DECIDERS, so no shared line changes.
SAT_SRC = ROOT / "python" / "corpus" / "sat" / "src"
SAT_PINNED = {(2, 3, "all"): ("arrow_2x3_all.cnf", "83a868d86a21b205d9f23fc2e8762c80252895dd90e23ac241cd2c0a69da9a4d"),
              (3, 3, "all"): ("arrow_3x3_all.cnf", "e63c4581955b40118c7beb2b4f6f504f28ecf18ac478c9520cfadda8f2f9ddb3")}


def _sat_clauses(raw: object, nvars: int) -> list[list[int]]:
    cl = as_list(raw)
    if cl is None or not cl:
        raise Refused("malformed_sat: cnf")
    out: list[list[int]] = []
    for c in cl:
        lits = as_list(c)
        if lits is None or any(isinstance(x, bool) or not isinstance(x, int) or x == 0 or abs(x) > nvars
                               for x in lits):
            raise Refused("malformed_sat: a clause with a literal 0, a non-integer or a variable out of range")
        out.append([int(cast(int, x)) for x in lits])
    return out


def _sat_dimacs(path: Path) -> tuple[int, list[list[int]]]:
    nvars = -1
    out: list[list[int]] = []
    cur: list[int] = []
    for line in path.read_text().splitlines():
        t = line.split()
        if not t or t[0] == "c":
            continue
        if t[0] == "p":
            nvars = int(t[2])
            continue
        for tok in t:
            x = int(tok)
            if x == 0:
                out.append(cur)
                cur = []
            else:
                cur.append(x)
    if nvars < 0 or cur:
        raise Internal(f"malformed DIMACS file {path.name}")
    return nvars, out


def decide_sat(data: object, ctx: Z3Context) -> tuple[bool, str]:
    obj = as_dict(data)
    if obj is None:
        raise Refused("malformed_data")
    if "cnf" in obj:
        nv = obj.get("nvars")
        if isinstance(nv, bool) or not isinstance(nv, int) or nv < 1:
            raise Refused("malformed_sat: nvars")
        nvars, clauses, what = nv, _sat_clauses(obj.get("cnf"), nv), "the CNF"
    else:
        key = cast("tuple[int, int, str]", (obj.get("voters"), obj.get("alts"), obj.get("iia_mode")))
        if key not in SAT_PINNED:
            raise Refused(f"out_of_scope: no pinned DIMACS file for the Arrow instance {key}")
        name, pin = SAT_PINNED[key]
        path = SAT_SRC / name
        if not path.exists() or sha(path) != pin:
            raise Internal(f"pinned DIMACS file {name} missing or its sha256 differs from the pin")
        nvars, clauses = _sat_dimacs(path)
        what = f"the pinned producer's {name}"
    sv = z3.Solver(ctx=ctx)
    b = [z3.Bool(f"x{i}", ctx) for i in range(nvars + 1)]
    for c in clauses:
        sv.add(zor([b[x] if x > 0 else z3.Not(b[-x]) for x in c], ctx))
    r = check(sv)
    if r == z3.unsat:
        return True, f"unsat: no assignment satisfies {what} ({len(clauses)} clauses, {nvars} variables)"
    m = sv.model()
    true = [v for v in range(1, nvars + 1) if z3.is_true(m.eval(b[v], model_completion=True))]
    tset = set(true)
    good = all(any((x in tset) if x > 0 else (-x not in tset) for x in c) for c in clauses)
    if not good:
        raise Internal(f"z3 returned a model that does not satisfy {what}")
    return False, f"sat: an assignment satisfies {what} (re-checked by evaluation; {len(true)} true variables)"


CERT_DIRS.append(ROOT / "python" / "corpus" / "sat")
FAMILY_OF.update({"B.sat_unsat": "sat", "B.arrow_base": "sat"})
FAMILIES = FAMILIES + ("sat",)  # type: ignore[assignment]  # the tuple above is inferred at length 7
MARG_DECIDERS.update({"B.sat_unsat": decide_sat, "B.arrow_base": decide_sat})


if __name__ == "__main__":
    sys.exit(main())
