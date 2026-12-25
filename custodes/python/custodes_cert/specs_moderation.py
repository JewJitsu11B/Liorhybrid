"""Specs of family F4, moderation (lean/Custodes/Inference/Moderation.lean).

Kept out of specs.py so that the shared registry changes by one appended import only; this module adds its
specs and producers to `specs.SPECS` and `specs.PRODUCERS` when it is imported (specs.py imports it last).

    Q.mod_conditional  one stratum: the exact Kan bounds L, U at x and the verdict against tau
                       (KanBounds.diagnose: accept iff tau < L, reject iff U < tau, abstain otherwise)
    Q.mod_contrast     two strata: the four exact bounds at x and the contrast verdict for "the effect in
                       stratum 1 exceeds the effect in stratum 2 by more than tau" (accept iff U2 + tau < L1,
                       reject iff U1 < L2 + tau, abstain otherwise)

Data (all rationals are canonical strings; "inf" is infinity, allowed in distances and in U only):

    stratum   {"d": [[q | "inf"]] (n x n), "pts": [int] (k >= 1 points), "vals": [q] (k values)}
    Q.mod_conditional  {"n", "x", "tau", "stratum", "L", "U", "verdict"}
    Q.mod_contrast     {"n", "x", "tau", "strata": [stratum, stratum], "L1", "U1", "L2", "U2", "verdict"}

The verdict is "accept", "reject" or "abstain". Every number the claim states (the bounds and the verdict)
is checked by the kernel; nothing is trusted from the producer. The query point and the observation points are
written as plain numbers that Lean tests against n (Inference/ModerationData.lean), so the ranges the decoder tests
are its own only for the message.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction as F
from typing import TypedDict

from . import moderation
from . import specs as _specs
from .schema import SchemaError, dec_q, enc_q, is_list, is_obj
from .specs import Data, Produced, Spec, TypedSpec, lidx, lq, lvec

MOD = "Custodes.Moderation."
INF_ = "Custodes.Inference."
MAX_POINTS = 12        # the kernel checks the triangle inequality over n^3 triples
MAX_OBS = 32
VERDICTS = {"accept": "accept", "reject": "reject", "abstain": "ambiguous"}   # JSON -> Lean Diagnosis

Ext = F | None


class StratumD(TypedDict):
    d: list[list[Ext]]
    pts: list[int]
    vals: list[F]


def _nat(v: object, what: str, lo: int, hi: int) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise SchemaError(f"{what} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


def _ext(v: object) -> Ext:
    return None if v == "inf" else dec_q(v)


def _enc_ext(v: Ext) -> str:
    return "inf" if v is None else enc_q(v)


def _nonneg(v: F, what: str) -> F:
    if v < 0:
        raise SchemaError(f"{what} must be nonnegative, got {enc_q(v)}")
    return v


def _stratum(v: object, n: int, what: str) -> StratumD:
    if not is_obj(v):
        raise SchemaError(f"{what} must be an object with d, pts, vals")
    if set(v) != {"d", "pts", "vals"}:   # an unknown key is a value nobody checks (specs.DATA_KEYS says why)
        raise SchemaError(f"{what}: the keys must be exactly d, pts, vals; got {', '.join(sorted(map(str, v)))}")
    d_raw = v.get("d")
    if not (is_list(d_raw) and len(d_raw) == n):
        raise SchemaError(f"{what}.d must be an {n} x {n} table")
    d: list[list[Ext]] = []
    for r in d_raw:
        if not (is_list(r) and len(r) == n):
            raise SchemaError(f"{what}.d must be an {n} x {n} table")
        row = [_ext(e) for e in r]
        for e in row:
            if e is not None:
                _nonneg(e, f"{what}.d entry")
        d.append(row)
    pts_raw, vals_raw = v.get("pts"), v.get("vals")
    if not (is_list(pts_raw) and is_list(vals_raw) and 1 <= len(pts_raw) == len(vals_raw) <= MAX_OBS):
        raise SchemaError(f"{what}: pts and vals must be lists of equal length in [1, {MAX_OBS}]")
    pts = [_nat(p, f"{what}.pts entry", 0, n - 1) for p in pts_raw]
    vals = [_nonneg(dec_q(x), f"{what}.vals entry") for x in vals_raw]
    return {"d": d, "pts": pts, "vals": vals}


def _verdict(v: object) -> str:
    if not isinstance(v, str) or v not in VERDICTS:
        raise SchemaError(f"verdict must be one of {sorted(VERDICTS)}, got {v!r}")
    return v


def _lext(v: Ext) -> str:
    return "none" if v is None else f"some ({lq(v)})"


def _stratum_def(name: str, n: int, s: StratumD) -> str:
    d = "![" + ", ".join(lvec(r, _lext) for r in s["d"]) + "]"
    return (f"def {name} : {MOD}Stratum {n} := {{ d := {d}, k := {len(s['pts'])}, "
            f"pt := {MOD}pointsOf {n} {lvec(s['pts'], str)} (by decide), val := {lvec(s['vals'], lq)} }}")


def _enc_stratum(s: StratumD) -> dict[str, object]:
    return {"d": [[_enc_ext(e) for e in r] for r in s["d"]], "pts": list(s["pts"]),
            "vals": [enc_q(v) for v in s["vals"]]}


def _as_stratum(d: Sequence[Sequence[Ext]], pts: Sequence[int], vals: Sequence[F]) -> StratumD:
    s: StratumD = {"d": [list(r) for r in d], "pts": list(pts), "vals": list(vals)}
    if not moderation.metric_ok(s["d"]):
        raise SchemaError("the distance table is not a Lawvere metric (diagonal, sign or triangle)")
    if not s["pts"] or not all(0 <= p < len(s["d"]) for p in s["pts"]) or len(s["pts"]) != len(s["vals"]):
        raise SchemaError("observations must be at least one, at points in range, one value each")
    if any(v < 0 for v in s["vals"]):
        raise SchemaError("observed values must be nonnegative")
    if not moderation.consistent(s["d"], s["pts"], s["vals"]):
        raise SchemaError("the observations are inconsistent: no admissible extension exists")
    return s


def _common(data: Data) -> tuple[int, int, F]:
    n = _nat(data.get("n"), "n", 1, MAX_POINTS)
    x = _nat(data.get("x"), "x", 0, n - 1)
    tau = _nonneg(dec_q(data.get("tau")), "tau")
    return n, x, tau


class CondD(TypedDict):
    n: int
    x: int
    tau: F
    stratum: StratumD
    L: F
    U: Ext
    verdict: str


class QModConditional(TypedSpec[CondD]):
    """One stratum: the exact bounds at x are L and U, and KanBounds.diagnose returns the verdict."""
    spec_id, field = "Q.mod_conditional", "Q"
    check = MOD + "checkCond st x tau lo up v"
    sound = MOD + "checkCond_sound"
    statement = ("(∃ M, " + MOD + "Stratum.Realizes st M) ∧ ∀ M, " + MOD + "Stratum.Realizes st M → "
                 + INF_ + "L M st.pt st.F x = ENNReal.ofReal (lo : ℝ) ∧ " + INF_ + "U M st.pt st.F x = "
                 + MOD + "xtoE up ∧ " + INF_ + "diagnose M st.pt st.F x (ENNReal.ofReal (tau : ℝ)) = v")

    def decode(self, data: Data) -> CondD:
        n, x, tau = _common(data)
        return {"n": n, "x": x, "tau": tau, "stratum": _stratum(data.get("stratum"), n, "stratum"),
                "L": _nonneg(dec_q(data.get("L")), "L"), "U": _ext(data.get("U")),
                "verdict": _verdict(data.get("verdict"))}

    def lean_defs(self, d: CondD) -> list[str]:
        return [_stratum_def("st", d["n"], d["stratum"]), f"def x : Fin {d['n']} := {lidx(d['x'])}",
                f"def tau : ℚ := {lq(d['tau'])}", f"def lo : ℚ := {lq(d['L'])}",
                f"def up : Option ℚ := {_lext(d['U'])}",
                f"def v : {INF_}Diagnosis := .{VERDICTS[d['verdict']]}"]

    @staticmethod
    def produce(d: Sequence[Sequence[Ext]], pts: Sequence[int], vals: Sequence[F], x: int, tau: F) -> Produced:
        s = _as_stratum(d, pts, vals)
        if not 0 <= x < len(s["d"]) or tau < 0:
            raise SchemaError("x must be a point and tau nonnegative")
        lo, up = moderation.bounds(s["d"], s["pts"], s["vals"], x)
        return {"n": len(s["d"]), "x": x, "tau": enc_q(tau), "stratum": _enc_stratum(s), "L": enc_q(lo),
                "U": _enc_ext(up), "verdict": moderation.cond_verdict(lo, up, tau)}


class ContrastD(TypedDict):
    n: int
    x: int
    tau: F
    s1: StratumD
    s2: StratumD
    L1: F
    U1: Ext
    L2: F
    U2: Ext
    verdict: str


class QModContrast(TypedSpec[ContrastD]):
    """Two strata: the four exact bounds at x, and the contrast verdict for 'the effect in stratum 1
    exceeds the effect in stratum 2 by more than tau'. The strata are independent extension problems; the
    claim bounds effect differences under the stated data only and is not a causal claim."""
    spec_id, field = "Q.mod_contrast", "Q"
    check = MOD + "checkContrast s1 s2 x tau lo1 up1 lo2 up2 v"
    sound = MOD + "checkContrast_sound"
    statement = ("(∃ M, " + MOD + "Stratum.Realizes s1 M) ∧ (∃ M, " + MOD + "Stratum.Realizes s2 M) ∧ "
                 "∀ M₁ M₂, " + MOD + "Stratum.Realizes s1 M₁ → " + MOD + "Stratum.Realizes s2 M₂ → "
                 + INF_ + "L M₁ s1.pt s1.F x = ENNReal.ofReal (lo1 : ℝ) ∧ " + INF_ + "U M₁ s1.pt s1.F x = "
                 + MOD + "xtoE up1 ∧ " + INF_ + "L M₂ s2.pt s2.F x = ENNReal.ofReal (lo2 : ℝ) ∧ "
                 + INF_ + "U M₂ s2.pt s2.F x = " + MOD + "xtoE up2 ∧ "
                 + INF_ + "contrast M₁ s1.pt s1.F M₂ s2.pt s2.F x (ENNReal.ofReal (tau : ℝ)) = v")

    def decode(self, data: Data) -> ContrastD:
        n, x, tau = _common(data)
        st = data.get("strata")
        if not (is_list(st) and len(st) == 2):
            raise SchemaError("strata must be a list of exactly two strata")
        return {"n": n, "x": x, "tau": tau, "s1": _stratum(st[0], n, "strata[0]"),
                "s2": _stratum(st[1], n, "strata[1]"), "L1": _nonneg(dec_q(data.get("L1")), "L1"),
                "U1": _ext(data.get("U1")), "L2": _nonneg(dec_q(data.get("L2")), "L2"),
                "U2": _ext(data.get("U2")), "verdict": _verdict(data.get("verdict"))}

    def lean_defs(self, d: ContrastD) -> list[str]:
        return [_stratum_def("s1", d["n"], d["s1"]), _stratum_def("s2", d["n"], d["s2"]),
                f"def x : Fin {d['n']} := {lidx(d['x'])}", f"def tau : ℚ := {lq(d['tau'])}",
                f"def lo1 : ℚ := {lq(d['L1'])}", f"def up1 : Option ℚ := {_lext(d['U1'])}",
                f"def lo2 : ℚ := {lq(d['L2'])}", f"def up2 : Option ℚ := {_lext(d['U2'])}",
                f"def v : {INF_}Diagnosis := .{VERDICTS[d['verdict']]}"]

    @staticmethod
    def produce(s1: tuple[Sequence[Sequence[Ext]], Sequence[int], Sequence[F]],
                s2: tuple[Sequence[Sequence[Ext]], Sequence[int], Sequence[F]], x: int, tau: F) -> Produced:
        a, b = _as_stratum(*s1), _as_stratum(*s2)
        if len(a["d"]) != len(b["d"]):
            raise SchemaError("the two strata must share the point set")
        if not 0 <= x < len(a["d"]) or tau < 0:
            raise SchemaError("x must be a point and tau nonnegative")
        l1, u1 = moderation.bounds(a["d"], a["pts"], a["vals"], x)
        l2, u2 = moderation.bounds(b["d"], b["pts"], b["vals"], x)
        return {"n": len(a["d"]), "x": x, "tau": enc_q(tau), "strata": [_enc_stratum(a), _enc_stratum(b)],
                "L1": enc_q(l1), "U1": _enc_ext(u1), "L2": enc_q(l2), "U2": _enc_ext(u2),
                "verdict": moderation.contrast_verdict(l1, u1, l2, u2, tau)}


SPECS: dict[str, Spec] = {s.spec_id: s for s in (QModConditional(), QModContrast())}
PRODUCERS: dict[str, Callable[..., Produced]] = {"Q.mod_conditional": QModConditional.produce,
                                                 "Q.mod_contrast": QModContrast.produce}

_specs.SPECS.update(SPECS)
_specs.PRODUCERS.update(PRODUCERS)
