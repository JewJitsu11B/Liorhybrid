"""Specs of the marginal-problem family (lean/Custodes/Inference/MarginalBounds.lean, on F1 and
Algebra/Marginal.lean).

Kept out of specs.py so that the shared registry changes by one appended import only; this module adds its
specs and producers to `specs.SPECS` and `specs.PRODUCERS` when it is imported.

    Q.marg_upper          sharp upper bound u on cf.p over every joint distribution p matching the tables
    Q.marg_lower          the mirror image, sharp lower bound l
    Q.marg_verdict        both bounds and the verdict against tau (accept iff tau < L, reject iff U < tau,
                          abstain otherwise; equality abstains)
    Q.marg_nonidentified  two joints matching every table with different targets
    Q.marg_no_joint       no joint distribution matches the tables (a Farkas vector)

Data (rationals are canonical strings):

    common   {"vars": [arity] (each >= 1, product <= 1024), "scopes": [[variable]] (nonempty, distinct
              variables), "tables": [[q]] (one per scope, its cells in mixed radix, first variable fastest;
              nonnegative, each summing to one)}
    upper    + {"c": [q] (one per joint cell), "u", "y" (one per marginal cell), "p_star"}
    lower    + {"c", "l", "y", "p_star"}
    verdict  + {"c", "tau", "L", "U", "y_lower", "p_lower", "y_upper", "p_upper", "verdict"}
    nonid.   + {"c", "p", "p_prime"}
    no_joint + {"y"}

Scope (G8): a bound states what the given tables allow, nothing about whether they are right; not a causal
claim and not a copula (no dependence structure is chosen); sharp relative to the stated tables only;
discrete variables only.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction as F
from typing import TypeVar, TypedDict

from . import marginal
from . import specs as _specs
from .schema import SchemaError, dec_q, dec_vec, enc_q, is_list
from .specs import Data, Produced, Spec, TypedSpec, lq, lvec

MB = "Custodes.MarginalBounds."
RV = "Custodes.LP.rv"
MAX_CELLS = 1024
MAX_ARITY = 64
MAX_VARS = 10
MAX_SCOPES = 32
VERDICTS = ("accept", "reject", "abstain")


class Common(TypedDict):
    k: int
    c: int
    vars: list[int]
    scopes: list[list[int]]
    tables: list[list[F]]


def _int(v: object, what: str, lo: int, hi: int) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise SchemaError(f"{what} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


def check_shape(ar: Sequence[int], scopes: Sequence[Sequence[int]], tables: Sequence[Sequence[F]]) -> None:
    """The shape rules shared by decode and produce."""
    if not 1 <= len(ar) <= MAX_VARS or any(not 1 <= a <= MAX_ARITY for a in ar):
        raise SchemaError(f"vars must list 1 to {MAX_VARS} arities in [1, {MAX_ARITY}]")
    if marginal.cells(ar) > MAX_CELLS:
        raise SchemaError(f"the joint has {marginal.cells(ar)} cells, more than {MAX_CELLS}")
    if not 1 <= len(scopes) <= MAX_SCOPES:
        raise SchemaError(f"scopes must be a list of 1 to {MAX_SCOPES} scopes")
    for scope in scopes:
        if not scope or len(set(scope)) != len(scope) or any(not 0 <= v < len(ar) for v in scope):
            raise SchemaError(f"scope {list(scope)} must list distinct variables in range, at least one")
    if len(tables) != len(scopes):
        raise SchemaError("one table per scope")
    for scope, t in zip(scopes, tables):
        if len(t) != marginal.scope_cells(ar, scope):
            raise SchemaError(f"the table of scope {list(scope)} must have {marginal.scope_cells(ar, scope)} cells")
        if any(x < 0 for x in t) or sum(t) != 1:
            raise SchemaError(f"the table of scope {list(scope)} must be nonnegative and sum to one")


def _common(data: Data) -> Common:
    ar_raw, sc_raw, tb_raw = data.get("vars"), data.get("scopes"), data.get("tables")
    if not (is_list(ar_raw) and is_list(sc_raw) and is_list(tb_raw)):
        raise SchemaError("vars, scopes and tables must be lists")
    ar = [_int(a, "an arity", 1, MAX_ARITY) for a in ar_raw]
    scopes: list[list[int]] = []
    for S in sc_raw:
        if not is_list(S):
            raise SchemaError("each scope must be a list of variables")
        scopes.append([_int(v, "a scope variable", 0, MAX_VARS - 1) for v in S])
    tables = [dec_vec(t, dec_q) for t in tb_raw]
    check_shape(ar, scopes, tables)
    k = len(marginal.rows(ar, scopes))
    return {"k": k, "c": marginal.cells(ar), "vars": ar, "scopes": scopes, "tables": tables}


def _common_defs(d: Common) -> list[str]:
    sc = "[" + ", ".join("[" + ", ".join(str(v) for v in S) + "]" for S in d["scopes"]) + "]"
    return [f"def ar : List ℕ := [{', '.join(str(a) for a in d['vars'])}]",
            f"def sc : List (List ℕ) := {sc}",
            f"def q : Fin {d['k']} → ℚ := {lvec(marginal.flat(d['tables']), lq)}"]


def _vec_def(name: str, n: int, v: Sequence[F]) -> str:
    return f"def {name} : Fin {n} → ℚ := {lvec(v, lq)}"


def _enc_common(ar: Sequence[int], scopes: Sequence[Sequence[int]],
                tables: Sequence[Sequence[F]]) -> Produced:
    check_shape(ar, scopes, tables)
    return {"vars": list(ar), "scopes": [list(S) for S in scopes], "tables": [[enc_q(x) for x in t] for t in tables]}


def _encv(v: Sequence[F]) -> list[str]:
    return [enc_q(x) for x in v]


def _cf(data: Data, c: int) -> list[F]:
    return dec_vec(data.get("c"), dec_q, c)


IN = "Custodes.MarginalBounds.InClass (Custodes.MarginalBounds.margM ar sc {k} {c}) q"
D = TypeVar("D", bound=Common)


class _MargSpec(TypedSpec[D]):
    """The checker call names the sizes k and c too, so it is formatted like the statement."""

    def body(self, d: D) -> str:
        fmt = {"k": d["k"], "c": d["c"]}
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\ntheorem cert : {self.check.format(**fmt)} = true := by decide +kernel\n\n"
                f"theorem result : {self.statement.format(**fmt)} :=\n  {self.sound} cert\n")


class UpperD(Common):
    cf: list[F]
    u: F
    y: list[F]
    p: list[F]


class QMargUpper(_MargSpec[UpperD]):
    """Sharp upper bound: every joint law matching the tables has cf.p <= u, and one attains u."""
    spec_id, field = "Q.marg_upper", "Q"
    check = MB + "checkMargUpper ar sc {k} {c} q cf u y p"
    sound = MB + "margUpper_sound"
    statement = (f"(∀ x, {IN} x → {RV} cf ⬝ᵥ x ≤ (u : ℝ)) ∧ ∃ x, {IN} x ∧ {RV} cf ⬝ᵥ x = (u : ℝ)")

    def decode(self, data: Data) -> UpperD:
        cm = _common(data)
        return {**cm, "cf": _cf(data, cm["c"]), "u": dec_q(data.get("u")),
                "y": dec_vec(data.get("y"), dec_q, cm["k"]), "p": dec_vec(data.get("p_star"), dec_q, cm["c"])}

    def lean_defs(self, d: UpperD) -> list[str]:
        return _common_defs(d) + [_vec_def("cf", d["c"], d["cf"]), f"def u : ℚ := {lq(d['u'])}",
                                  _vec_def("y", d["k"], d["y"]), _vec_def("p", d["c"], d["p"])]

    @staticmethod
    def produce(ar: Sequence[int], scopes: Sequence[Sequence[int]], tables: Sequence[Sequence[F]],
                cf: Sequence[F]) -> Produced:
        base = _enc_common(ar, scopes, tables)
        u, y, p = marginal.bound(ar, scopes, tables, cf, "upper")
        return {**base, "c": _encv(cf), "u": enc_q(u), "y": _encv(y), "p_star": _encv(p)}


class LowerD(Common):
    cf: list[F]
    l: F
    y: list[F]
    p: list[F]


class QMargLower(_MargSpec[LowerD]):
    """Sharp lower bound: every joint law matching the tables has cf.p >= l, and one attains l."""
    spec_id, field = "Q.marg_lower", "Q"
    check = MB + "checkMargLower ar sc {k} {c} q cf l y p"
    sound = MB + "margLower_sound"
    statement = (f"(∀ x, {IN} x → (l : ℝ) ≤ {RV} cf ⬝ᵥ x) ∧ ∃ x, {IN} x ∧ {RV} cf ⬝ᵥ x = (l : ℝ)")

    def decode(self, data: Data) -> LowerD:
        cm = _common(data)
        return {**cm, "cf": _cf(data, cm["c"]), "l": dec_q(data.get("l")),
                "y": dec_vec(data.get("y"), dec_q, cm["k"]), "p": dec_vec(data.get("p_star"), dec_q, cm["c"])}

    def lean_defs(self, d: LowerD) -> list[str]:
        return _common_defs(d) + [_vec_def("cf", d["c"], d["cf"]), f"def l : ℚ := {lq(d['l'])}",
                                  _vec_def("y", d["k"], d["y"]), _vec_def("p", d["c"], d["p"])]

    @staticmethod
    def produce(ar: Sequence[int], scopes: Sequence[Sequence[int]], tables: Sequence[Sequence[F]],
                cf: Sequence[F]) -> Produced:
        base = _enc_common(ar, scopes, tables)
        lo, y, p = marginal.bound(ar, scopes, tables, cf, "lower")
        return {**base, "c": _encv(cf), "l": enc_q(lo), "y": _encv(y), "p_star": _encv(p)}


class VerdictD(Common):
    cf: list[F]
    tau: F
    L: F
    U: F
    yl: list[F]
    pl: list[F]
    yu: list[F]
    pu: list[F]
    verdict: str


class QMargVerdict(_MargSpec[VerdictD]):
    """Both sharp bounds and the verdict against tau, which is exactly what holds across the class."""
    spec_id, field = "Q.marg_verdict", "Q"
    check = MB + "checkMargVerdict ar sc {k} {c} q cf lo up tau yl pl yu pu v"
    sound = MB + "margVerdict_sound"
    statement = (f"(∀ x, {IN} x → (lo : ℝ) ≤ {RV} cf ⬝ᵥ x ∧ {RV} cf ⬝ᵥ x ≤ (up : ℝ)) ∧ "
                 f"(v = .accept ↔ ∀ x, {IN} x → (tau : ℝ) < {RV} cf ⬝ᵥ x) ∧ "
                 f"(v = .reject ↔ ∀ x, {IN} x → {RV} cf ⬝ᵥ x < (tau : ℝ)) ∧ "
                 f"(v = .abstain ↔ (∃ x, {IN} x ∧ {RV} cf ⬝ᵥ x ≤ (tau : ℝ)) ∧ "
                 f"∃ x, {IN} x ∧ (tau : ℝ) ≤ {RV} cf ⬝ᵥ x)")

    def decode(self, data: Data) -> VerdictD:
        cm = _common(data)
        v = data.get("verdict")
        if not isinstance(v, str) or v not in VERDICTS:
            raise SchemaError(f"verdict must be one of {list(VERDICTS)}, got {v!r}")
        k, c = cm["k"], cm["c"]
        return {**cm, "cf": _cf(data, c), "tau": dec_q(data.get("tau")), "L": dec_q(data.get("L")),
                "U": dec_q(data.get("U")), "yl": dec_vec(data.get("y_lower"), dec_q, k),
                "pl": dec_vec(data.get("p_lower"), dec_q, c), "yu": dec_vec(data.get("y_upper"), dec_q, k),
                "pu": dec_vec(data.get("p_upper"), dec_q, c), "verdict": v}

    def lean_defs(self, d: VerdictD) -> list[str]:
        k, c = d["k"], d["c"]
        return _common_defs(d) + [
            _vec_def("cf", c, d["cf"]), f"def lo : ℚ := {lq(d['L'])}", f"def up : ℚ := {lq(d['U'])}",
            f"def tau : ℚ := {lq(d['tau'])}", _vec_def("yl", k, d["yl"]), _vec_def("pl", c, d["pl"]),
            _vec_def("yu", k, d["yu"]), _vec_def("pu", c, d["pu"]),
            f"def v : Custodes.Inference.Verdict := .{d['verdict']}"]

    @staticmethod
    def produce(ar: Sequence[int], scopes: Sequence[Sequence[int]], tables: Sequence[Sequence[F]],
                cf: Sequence[F], tau: F) -> Produced:
        base = _enc_common(ar, scopes, tables)
        lo, yl, pl = marginal.bound(ar, scopes, tables, cf, "lower")
        up, yu, pu = marginal.bound(ar, scopes, tables, cf, "upper")
        return {**base, "c": _encv(cf), "tau": enc_q(tau), "L": enc_q(lo), "U": enc_q(up),
                "y_lower": _encv(yl), "p_lower": _encv(pl), "y_upper": _encv(yu), "p_upper": _encv(pu),
                "verdict": marginal.verdict(lo, up, tau)}


class TwoD(Common):
    cf: list[F]
    p: list[F]
    p2: list[F]


class QMargNonidentified(_MargSpec[TwoD]):
    """Two joint laws match every table and give different targets: the target is not identified."""
    spec_id, field = "Q.marg_nonidentified", "Q"
    check = MB + "checkMargTwo ar sc {k} {c} q cf p p2"
    sound = MB + "margTwo_sound"
    statement = f"∃ x x', {IN} x ∧ {IN} x' ∧ {RV} cf ⬝ᵥ x ≠ {RV} cf ⬝ᵥ x'"

    def decode(self, data: Data) -> TwoD:
        cm = _common(data)
        c = cm["c"]
        return {**cm, "cf": _cf(data, c), "p": dec_vec(data.get("p"), dec_q, c),
                "p2": dec_vec(data.get("p_prime"), dec_q, c)}

    def lean_defs(self, d: TwoD) -> list[str]:
        c = d["c"]
        return _common_defs(d) + [_vec_def("cf", c, d["cf"]), _vec_def("p", c, d["p"]),
                                  _vec_def("p2", c, d["p2"])]

    @staticmethod
    def produce(ar: Sequence[int], scopes: Sequence[Sequence[int]], tables: Sequence[Sequence[F]],
                cf: Sequence[F]) -> Produced:
        base = _enc_common(ar, scopes, tables)
        lo, _, pl = marginal.bound(ar, scopes, tables, cf, "lower")
        up, _, pu = marginal.bound(ar, scopes, tables, cf, "upper")
        if lo == up:
            raise SchemaError(f"the target is identified (every matching joint gives {enc_q(lo)})")
        return {**base, "c": _encv(cf), "p": _encv(pl), "p_prime": _encv(pu)}


class NoJointD(Common):
    y: list[F]


class QMargNoJoint(_MargSpec[NoJointD]):
    """No joint distribution matches the tables (impossibility, by a Farkas vector)."""
    spec_id, field = "Q.marg_no_joint", "Q"
    check = MB + "checkMargNoJoint ar sc {k} {c} q y"
    sound = MB + "margNoJoint_sound"
    statement = f"¬ ∃ x, {IN} x"

    def decode(self, data: Data) -> NoJointD:
        cm = _common(data)
        return {**cm, "y": dec_vec(data.get("y"), dec_q, cm["k"])}

    def lean_defs(self, d: NoJointD) -> list[str]:
        return _common_defs(d) + [_vec_def("y", d["k"], d["y"])]

    @staticmethod
    def produce(ar: Sequence[int], scopes: Sequence[Sequence[int]], tables: Sequence[Sequence[F]]) -> Produced:
        base = _enc_common(ar, scopes, tables)
        try:
            y = marginal.no_joint(ar, scopes, tables)
        except ValueError as e:
            raise SchemaError(str(e)) from e
        return {**base, "y": _encv(y)}


def _refuse_no_joint(fn: Callable[..., Produced]) -> Callable[..., Produced]:
    """A bound over inconsistent tables is refused (vacuity): certify Q.marg_no_joint instead."""
    def wrapped(*args: object) -> Produced:
        try:
            return fn(*args)
        except marginal.NoJoint as e:
            raise SchemaError("the tables admit no joint distribution: a bound would be vacuous "
                              "(certify Q.marg_no_joint instead)") from e
    return wrapped


SPECS: dict[str, Spec] = {s.spec_id: s for s in (QMargUpper(), QMargLower(), QMargVerdict(),
                                                 QMargNonidentified(), QMargNoJoint())}
PRODUCERS: dict[str, Callable[..., Produced]] = {
    "Q.marg_upper": _refuse_no_joint(QMargUpper.produce), "Q.marg_lower": _refuse_no_joint(QMargLower.produce),
    "Q.marg_verdict": _refuse_no_joint(QMargVerdict.produce),
    "Q.marg_nonidentified": _refuse_no_joint(QMargNonidentified.produce),
    "Q.marg_no_joint": QMargNoJoint.produce}

_specs.SPECS.update(SPECS)
_specs.PRODUCERS.update(PRODUCERS)
