"""Specs of family F3b, Boolean certificates (field `B`; lean/Custodes/Social/Rup.lean and Arrow.lean).

Kept out of specs.py so that the shared registry changes by one appended import only; this module adds its
specs and producers to `specs.SPECS` and `specs.PRODUCERS` when it is imported.

Data:

    B.sat_unsat    nvars   the DIMACS variable count, 1 .. 2^20
                   cnf     the clauses, DIMACS literals (nonzero integers, |l| <= nvars)
                   lrat    the RUP steps [[id, [literals], [hints]], ...], deletions dropped
    B.arrow_base   voters  1 .. 3
                   alts    1 .. 3
                   iia_mode  "all" (decision 1: IIA over every pair of profiles; the only encoding shipped)
                   lrat    as above, refuting the CNF `Arrow.arrowCNF voters alts` that Lean generates

The claims. `B.sat_unsat`: `Rup.UnsatZ f`, no assignment satisfies the CNF `f` as written (DIMACS reading).
`B.arrow_base`: `¬ ∃ F : SWF voters alts, Pareto F ∧ IIA F ∧ NonDictatorial F`, for that finite instance only.
The CNF of an Arrow certificate is never data: it is the one `Arrow.lean` generates, and its meaning is
certified by the proved lemma `arrowCNF_sound` inside Lean (decision 2). The library already closes the two
instances the corpus carries (`Custodes.Social.ArrowBase.arrow_2x3`, `arrow_3x3`, the same producer's proofs).

The decoder refuses only form, never values (the line of the F3 arms): a literal 0 (a DIMACS terminator,
which `Rup.ofInt` would read as a negative literal of variable 0), a variable outside 1..nvars, step ids
that do not increase or do not lie above the input clauses, a hint that names a later or unknown clause,
and the size limits. Whether each step is a RUP consequence and whether the empty clause is derived is the
kernel's (`Rup.check`): a corrupted proof reaches it and is REJECTed there.

Step literals are written to Lean as `Nat` codes (`2 v`, `2 v + 1`); the CNF of `B.sat_unsat` is written as
DIMACS `Int` literals and converted by `Rup.ofDimacs` inside the kernel, so the statement is about the
certificate's numbers. A wrong step encoding could only make the kernel check a different proof, which is
sound either way. Lists are split so that no definition holds more than 128 elements, joined with
`Rup.concat` (measured reasons in `Rup.lean` and the step 3 report).
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import TypedDict

from . import specs as _specs
from .schema import SchemaError, is_list
from .specs import Data, Produced, Spec, TypedSpec, zlit

R = "Custodes.Social.Rup."
A = "Custodes.Social.Arrow."
MAX_VARS = 1 << 20
MAX_CLAUSES = 1_000_000
MAX_STEPS = 1_000_000
MAX_LITS = 20_000_000      # literals over the CNF and every step clause
MAX_HINTS = 50_000_000     # hints over every step
MAX_STEP_ID = (1 << 63) - 1  # the trie stores ids below 2^64 (`Rup.fuel`)
ARROW_MAX_VOTERS = 3
ARROW_MAX_ALTS = 3
IIA_MODES = ("all",)
LONG = 128                 # no Lean definition holds more elements than this
CNF_PART = 16              # clauses per leaf definition of the CNF
STEP_PART = 32             # steps per leaf definition of the proof

Step = tuple[int, list[int], list[int]]


def _int(v: object, what: str, lo: int, hi: int) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise SchemaError(f"{what} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


class _Count:
    def __init__(self) -> None:
        self.lits = 0
        self.hints = 0

    def add_lits(self, k: int) -> None:
        self.lits += k
        if self.lits > MAX_LITS:
            raise SchemaError(f"more than {MAX_LITS} literals in all")

    def add_hints(self, k: int) -> None:
        self.hints += k
        if self.hints > MAX_HINTS:
            raise SchemaError(f"more than {MAX_HINTS} hints in all")


def _clause(v: object, nvars: int, what: str, cnt: _Count) -> list[int]:
    if not is_list(v):
        raise SchemaError(f"{what} must be a list of literals")
    cnt.add_lits(len(v))
    out: list[int] = []
    for x in v:
        if not isinstance(x, int) or isinstance(x, bool):
            raise SchemaError(f"{what}: literal {x!r} is not an integer")
        if x == 0:
            raise SchemaError(f"{what}: literal 0 (0 ends a DIMACS clause; it is never a literal)")
        if abs(x) > nvars:
            raise SchemaError(f"{what}: variable {abs(x)} outside 1..{nvars}")
        out.append(x)
    return out


def _lrat(v: object, nvars: int, nclauses: int | None, cnt: _Count) -> list[Step]:
    """The steps: ids strictly increasing (so none is reused), the first above the input clause count when
    the CNF is data (`B.sat_unsat`; for `B.arrow_base` the CNF is generated in Lean, so only above 0), and
    every hint a positive id below its own step (RUP only: no negative RAT hints). Whether a hint names a
    clause that exists is the kernel's (`Trie.find?` returns none and the step fails)."""
    if not is_list(v) or not 1 <= len(v) <= MAX_STEPS:
        raise SchemaError(f"lrat must be a list of 1 to {MAX_STEPS} steps")
    out: list[Step] = []
    prev = nclauses if nclauses is not None else 0
    for k, s in enumerate(v):
        if not is_list(s) or len(s) != 3:
            raise SchemaError(f"lrat[{k}] must be [id, [literals], [hints]]")
        sid = s[0]
        if not isinstance(sid, int) or isinstance(sid, bool) or sid <= prev:
            raise SchemaError(f"lrat[{k}]: step id {sid!r} must be an integer above {prev} "
                              f"({'the previous step id: ids strictly increase, none is reused' if k else 'the input clause count'})")
        if sid > MAX_STEP_ID:
            raise SchemaError(f"lrat[{k}]: step id {sid} above {MAX_STEP_ID}")
        c = _clause(s[1], nvars, f"lrat[{k}] clause", cnt)
        hs = s[2]
        if not is_list(hs):
            raise SchemaError(f"lrat[{k}]: hints must be a list")
        cnt.add_hints(len(hs))
        hints: list[int] = []
        for h in hs:
            if not isinstance(h, int) or isinstance(h, bool) or h <= 0:
                raise SchemaError(f"lrat[{k}]: hint {h!r} must be a positive clause id (RUP only, no RAT)")
            if h >= sid:
                raise SchemaError(f"lrat[{k}]: hint {h} does not refer to an earlier id than the step's own {sid}")
            hints.append(h)
        out.append((sid, c, hints))
        prev = sid
    return out


def code(lit: int) -> int:
    """The `Rup.Lit` code of a DIMACS literal: `2 v` for v, `2 v + 1` for -v (`Rup.ofInt`)."""
    return 2 * lit if lit > 0 else 2 * (-lit) + 1


class _Emit:
    """Lean definitions with at most LONG elements each; long lists become sub-definitions joined by
    `Rup.concat` in a tree (a left-nested `++` makes the kernel re-walk earlier parts)."""

    def __init__(self, prefix: str) -> None:
        self.lines: list[str] = []
        self.n = 0
        self.prefix = prefix

    def fresh(self, base: str) -> str:
        self.n += 1
        return f"{self.prefix}{base}_{self.n}"

    def listdef(self, name: str, typ: str, items: list[str], size: int = LONG) -> None:
        if len(items) <= size:
            self.lines.append(f"def {name} : {typ} := [" + ", ".join(items) + "]")
            return
        subs: list[str] = []
        for j in range(0, len(items), size):
            subs.append(self.fresh(name))
            self.lines.append(f"def {subs[-1]} : {typ} := [" + ", ".join(items[j:j + size]) + "]")
        while len(subs) > LONG:
            groups: list[str] = []
            for j in range(0, len(subs), LONG):
                groups.append(self.fresh(name + "_g"))
                self.lines.append(f"def {groups[-1]} : {typ} := {R}concat [" + ", ".join(subs[j:j + LONG]) + "]")
            subs = groups
        self.lines.append(f"def {name} : {typ} := {R}concat [" + ", ".join(subs) + "]")

    def value(self, base: str, typ: str, xs: list[str]) -> str:
        if len(xs) <= LONG:
            return "[" + ", ".join(xs) + "]"
        name = self.fresh(base)
        self.listdef(name, typ, xs)
        return name


def _steps_defs(e: _Emit, steps: Sequence[Step]) -> None:
    items: list[str] = []
    for sid, c, h in steps:
        cl = e.value("sc", f"{R}Clause", [str(code(x)) for x in c])
        hs = e.value("sh", "List Nat", [str(x) for x in h])
        items.append(f"({sid}, {cl}, {hs})")
    e.listdef("proof", f"List {R}Step", items, STEP_PART)


def _wrap(defs: list[str], thms: list[str]) -> str:
    # data joined by `concat` (kernel only, see Rup.lean): no compiled code
    return "\n".join(["noncomputable section", "", *defs, "", *thms, "", "end"]) + "\n"


def _enc_steps(steps: Sequence[Step]) -> list[list[object]]:
    return [[sid, list(c), list(h)] for sid, c, h in steps]


# ---------------------------------------------------------------- B.sat_unsat

class SatUnsatD(TypedDict):
    nvars: int
    cnf: list[list[int]]
    lrat: list[Step]


class BSatUnsat(TypedSpec[SatUnsatD]):
    """The CNF, read as DIMACS, has no satisfying assignment: every RUP step is checked by the kernel."""
    spec_id, field = "B.sat_unsat", "B"
    check = R + "check (" + R + "ofDimacs f) proof"
    sound = R + "unsatZ_of_unsat (" + R + "check_sound _ _ cert)"
    statement = R + "UnsatZ f"

    def decode(self, data: Data) -> SatUnsatD:
        if set(data) != {"nvars", "cnf", "lrat"}:
            raise SchemaError(f"B.sat_unsat data keys must be nvars, cnf, lrat; got {sorted(data)}")
        nvars = _int(data.get("nvars"), "nvars", 1, MAX_VARS)
        raw = data.get("cnf")
        if not is_list(raw) or not 1 <= len(raw) <= MAX_CLAUSES:
            raise SchemaError(f"cnf must be a list of 1 to {MAX_CLAUSES} clauses")
        cnt = _Count()
        cnf = [_clause(c, nvars, f"cnf[{k}]", cnt) for k, c in enumerate(raw)]
        return {"nvars": nvars, "cnf": cnf, "lrat": _lrat(data.get("lrat"), nvars, len(cnf), cnt)}

    def lean_defs(self, d: SatUnsatD) -> list[str]:
        e = _Emit("")
        items = [e.value("w", "List Int", [zlit(x) for x in c]) for c in d["cnf"]]
        e.listdef("f", "List (List Int)", items, CNF_PART)
        _steps_defs(e, d["lrat"])
        return e.lines

    def body(self, d: SatUnsatD) -> str:
        return _wrap(self.lean_defs(d), [
            f"theorem cert : {self.check} = true := by decide +kernel", "",
            f"theorem result : {self.statement} :=", f"  {self.sound}"])

    @staticmethod
    def produce(nvars: int, cnf: Sequence[Sequence[int]], lrat: Sequence[Step]) -> Produced:
        data: Produced = {"nvars": nvars, "cnf": [list(c) for c in cnf], "lrat": _enc_steps(lrat)}
        BSatUnsat().decode(data)
        return data


# ---------------------------------------------------------------- B.arrow_base

class ArrowD(TypedDict):
    voters: int
    alts: int
    iia_mode: str
    lrat: list[Step]


def arrow_nvars(voters: int, alts: int) -> int:
    """The variables of `arrowCNF voters alts`: one per profile and unordered pair (`Arrow.var`)."""
    n: int = math.factorial(alts) ** voters * (alts * (alts - 1) // 2)
    return n


def arrow_statement(voters: int | str, alts: int | str) -> str:
    return (f"¬ ∃ F : {A}SWF {voters} {alts}, {A}Pareto F ∧ {A}IIA F ∧ {A}NonDictatorial F")


class BArrowBase(TypedSpec[ArrowD]):
    """No social welfare function for this many voters and alternatives satisfies Pareto, IIA and
    non-dictatorship: the LRAT refutes the CNF Lean generates, and `arrow_of_unsat` carries that back."""
    spec_id, field = "B.arrow_base", "B"
    check = R + "check (" + A + "arrowCNF {voters} {alts}) proof"
    sound = A + "arrow_of_unsat (" + R + "check_sound _ _ cert)"
    statement = arrow_statement("{voters}", "{alts}")   # formatted with the instance in `body`

    def decode(self, data: Data) -> ArrowD:
        if set(data) != {"voters", "alts", "iia_mode", "lrat"}:
            raise SchemaError(f"B.arrow_base data keys must be voters, alts, iia_mode, lrat; got {sorted(data)}")
        voters = _int(data.get("voters"), "voters", 1, ARROW_MAX_VOTERS)
        alts = _int(data.get("alts"), "alts", 1, ARROW_MAX_ALTS)
        mode = data.get("iia_mode")
        if mode not in IIA_MODES:
            raise SchemaError(f"iia_mode must be one of {list(IIA_MODES)} (decision 1), got {mode!r}")
        nv = max(1, arrow_nvars(voters, alts))
        return {"voters": voters, "alts": alts, "iia_mode": "all",
                "lrat": _lrat(data.get("lrat"), nv, None, _Count())}

    def lean_defs(self, d: ArrowD) -> list[str]:
        e = _Emit("")
        _steps_defs(e, d["lrat"])
        return e.lines

    def body(self, d: ArrowD) -> str:
        chk = self.check.format(voters=d["voters"], alts=d["alts"])
        return _wrap(self.lean_defs(d), [
            f"theorem cert : {chk} = true := by decide +kernel", "",
            f"theorem result : {self.statement.format(voters=d['voters'], alts=d['alts'])} :=", f"  {self.sound}"])

    @staticmethod
    def produce(voters: int, alts: int, lrat: Sequence[Step], iia_mode: str = "all") -> Produced:
        data: Produced = {"voters": voters, "alts": alts, "iia_mode": iia_mode, "lrat": _enc_steps(lrat)}
        BArrowBase().decode(data)
        return data


# ---------------------------------------------------------------- scope text (G8)

ARROW_SCOPE = ("no social welfare function for {voters} voters and {alts} alternatives satisfies Pareto, IIA "
               "and non-dictatorship; this finite instance only. Arrow's general theorem (Arrow 1951) is not "
               "certified: it follows from the base case by the cited reduction (Tang and Lin 2009), which no "
               "certificate checks")
SAT_SCOPE = "the CNF as written (DIMACS reading) has no satisfying assignment; nothing about what it encodes"
SCOPE: dict[str, str] = {"B.sat_unsat": SAT_SCOPE, "B.arrow_base": ARROW_SCOPE}

_CITES_CERT = re.compile(r"B\.arrow_base|ArrowBase\.arrow_[0-9]x[0-9]|arrow_[0-9]x[0-9]\b")
_AS_THEOREM = re.compile(r"Arrow(?:'s|’s)?\s+(?:impossibility\s+)?theorem|Arrow\s+impossibility", re.IGNORECASE)
_REDUCTION = re.compile(r"Tang\s+(?:and|&)\s+Lin|TangLin2009|Tang--Lin|Tang-Lin", re.IGNORECASE)


def scope_violations(text: str) -> list[str]:
    """Scope rule for G8: a paragraph (blank-line separated) that cites a `B.arrow_base` certificate (or the
    library theorems `ArrowBase.arrow_2x3`, `arrow_3x3`) and calls it Arrow's theorem must cite the reduction
    from the base case (Tang and Lin 2009); otherwise it states more than the certificate does. Returns one
    message per offending paragraph, naming the rule `arrow-base-scope`."""
    out: list[str] = []
    for k, para in enumerate(re.split(r"\n\s*\n", text)):
        if _CITES_CERT.search(para) and _AS_THEOREM.search(para) and not _REDUCTION.search(para):
            line = text[:text.find(para)].count("\n") + 1 if para in text else 0
            out.append(f"arrow-base-scope: paragraph {k + 1} (line {line}) cites a B.arrow_base certificate as "
                       f"Arrow's theorem without the cited reduction from the base case (Tang and Lin 2009); "
                       f"the certificate states the finite instance only")
    return out


SPECS: dict[str, Spec] = {s.spec_id: s for s in (BSatUnsat(), BArrowBase())}
PRODUCERS: dict[str, Callable[..., Produced]] = {"B.sat_unsat": BSatUnsat.produce,
                                                 "B.arrow_base": BArrowBase.produce}

_specs.SPECS.update(SPECS)
_specs.PRODUCERS.update(PRODUCERS)
