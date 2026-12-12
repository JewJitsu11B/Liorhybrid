"""Appendix Oy: Definition Oy.1 (full generation axiom, Lean `Generates`), Proposition Oy.2, Corollary Oy.3,
attainment of consensus with exhaustiveness at an isolated time, Example Oy.4 and Proposition Oy.5.

Unlike oy/oy_check.py, runs here obey only the axiom as stated: Res_t may shrink, need not lie inside Obj_t,
may contain objections never on record, and Obj may gain any number of objections per step.
"""
from __future__ import annotations

from collections.abc import Callable

from hypothesis import example, find, given
from hypothesis import strategies as st

from nl_core import Prop, all_subsets, cfg, cover

State = tuple[frozenset[int], frozenset[int], bool]  # (Obj, Res, con)
Run = tuple[State, ...]  # finite prefix s_0, ..., s_T

PROPS: list[Prop] = []


# ----------------------------------------------------------------------------- definitions (match Oy.lean)

def exh(s: State) -> bool:
    """Lean `Exh x := x.obj ⊆ x.res`."""
    return s[0] <= s[1]


def generates(run: Run) -> bool:
    """Lean `Generates` restricted to the transitions t → t+1 inside the prefix."""
    for t in range(len(run) - 1):
        (o0, _, c0), (o1, r1, _) = run[t], run[t + 1]
        if not o0 <= o1:
            return False
        if c0 and not any(o not in o0 and o not in r1 for o in o1):
            return False
    return True


def consensus_count(run: Run, t: int) -> int:
    """Lean `consensusCount s t = #{u < t : con u}`."""
    return sum(1 for u in range(t) if run[u][2])


# ----------------------------------------------------------------------------- generator for the full axiom

@st.composite
def runs(draw: st.DrawFn, max_t: int = 8, universe: int = 16) -> Run:
    """A finite prefix obeying the full generation axiom.

    Obj_0 ⊆ [0, universe); con_t arbitrary; Obj_{t+1} = Obj_t ∪ (arbitrary extra) ∪ ({o_t} if con_t) with o_t a fresh
    objection (o_t ∉ Obj_t); Res_t arbitrary (superset of Obj, subset of Obj, or unrelated, including objections not
    on record, and free to shrink), except that o_t ∉ Res_{t+1} after a consensus. Note Res_{t+1} may contain
    other new objections, and Obj may grow by many elements at once.
    """
    nat = st.integers(0, universe - 1)
    t_max = draw(st.integers(0, max_t))

    def draw_res(obj: frozenset[int]) -> frozenset[int]:
        mode = draw(st.sampled_from(["super", "sub", "any", "equal"]))
        if mode == "equal":
            return obj
        if mode == "super":
            return obj | draw(st.frozensets(nat, max_size=4))
        if mode == "sub":
            return frozenset(o for o in obj if draw(st.booleans()))
        return draw(st.frozensets(nat, max_size=8))

    obj0 = draw(st.frozensets(nat, max_size=6))
    states: list[State] = [(obj0, draw_res(obj0), draw(st.booleans()))]
    for _ in range(t_max):
        obj, _, con = states[-1]
        new = obj | draw(st.frozensets(nat, max_size=3))
        fresh: int | None = None
        if con:
            top = max(new | obj, default=-1) + 2
            cands = [o for o in range(top) if o not in obj]
            fresh = draw(st.sampled_from(cands))
            new = new | {fresh}
        res = draw_res(new)
        if fresh is not None:
            res = res - {fresh}
        states.append((new, res, draw(st.booleans())))
    return tuple(states)


@st.composite
def arbitrary_runs(draw: st.DrawFn) -> Run:
    """Unconstrained short sequences over a 3-element universe (most violate the axiom; those that obey it are
    exactly the runs the implication in the paper quantifies over)."""
    sub = st.frozensets(st.integers(0, 2), max_size=3)
    return tuple(draw(st.lists(st.tuples(sub, sub, st.booleans()), min_size=1, max_size=4)))


# ----------------------------------------------------------------------------- claims

def check_claims(run: Run, m: int) -> None:
    """Assert Prop Oy.2(a),(b),(c) and Cor Oy.3 (both clauses, on the prefix) for a run obeying the axiom."""
    T = len(run)
    for t in range(T - 1):
        if run[t][2]:
            assert not exh(run[t + 1]), ("Oy.2(a)", t, run)
        both = run[t][2] and exh(run[t])
        both1 = run[t + 1][2] and exh(run[t + 1])
        assert not (both and both1), ("Oy.3 first clause", t, run)
    for t in range(T):
        cnt = consensus_count(run, t)
        assert len(run[t][0]) >= len(run[0][0]) + cnt, ("Oy.2(b)", t, run)
        if cnt > m - len(run[0][0]):  # integer comparison, as in the paper
            assert len(run[t][0]) > m, ("Oy.2(c)", t, m, run)
            cover("oy2c: hypothesis of (c) met")
    # Cor Oy.3 second clause on the prefix: no t0 with Con ∧ Exh at every t in [t0, T) when T − t0 ≥ 2
    for t0 in range(T - 1):
        assert not all(run[t][2] and exh(run[t]) for t in range(t0, T)), ("Oy.3 second clause", t0, run)


N_OY = 1500


@cfg(N_OY)
@given(runs(), st.integers(0, 20))
@example(((frozenset(), frozenset(), True), (frozenset({0}), frozenset({1}), False)), 0)
@example(((frozenset({0}), frozenset({0, 5}), True), (frozenset({0, 1, 2}), frozenset({2}), True),
          (frozenset({0, 1, 2, 3}), frozenset(), False)), 1)
def oy2_oy3_full_axiom(run: Run, m: int) -> None:
    """Prop Oy.2(a),(b),(c) and Cor Oy.3 on runs obeying the FULL generation axiom (m = number of agents)."""
    assert generates(run)
    check_claims(run, m)
    if any(not (run[t][1] <= run[t][0]) for t in range(len(run))):
        cover("oy: Res not inside Obj")
    if any(not (run[t][1] <= run[t + 1][1]) for t in range(len(run) - 1)):
        cover("oy: Res shrinks")
    if any(run[t][2] and exh(run[t]) for t in range(len(run))):
        cover("oy: Con ∧ Exh at some time")


PROPS.append(Prop("oy2_oy3_full_axiom", "Prop Oy.2(a),(b),(c); Cor Oy.3 (full axiom)", N_OY,
                  "runs(): length ≤ 9, universe 16 + fresh, Res arbitrary/shrinking/outside Obj; m ∈ [0,20]",
                  oy2_oy3_full_axiom))

N_OY_ARB = 1500


@cfg(N_OY_ARB)
@given(arbitrary_runs(), st.integers(0, 6))
def oy2_oy3_arbitrary_filtered(run: Run, m: int) -> None:
    """Same claims, quantified over unconstrained sequences: Generates(run) ⇒ claims (checker independent of the generator)."""
    if generates(run):
        cover("oy-arbitrary: run obeys the axiom")
        if any(s[2] for s in run[:-1]):
            cover("oy-arbitrary: obeys axiom with a consensus before the end")
        check_claims(run, m)


PROPS.append(Prop("oy2_oy3_arbitrary_filtered", "Prop Oy.2, Cor Oy.3 (implication over unconstrained sequences)",
                  N_OY_ARB, "arbitrary length ≤ 4 sequences over {0,1,2}, filtered by Generates", oy2_oy3_arbitrary_filtered))

# ----------------------------------------------------------------------------- existence and mutation checks (find)

FOUND: dict[str, str] = {}


def _find(name: str, strat: st.SearchStrategy[Run], cond: Callable[[Run], bool], n: int) -> Run:
    r = find(strat, cond, settings=cfg(n))
    FOUND[name] = repr(r)
    return r


def isolated_attainment(run: Run) -> bool:
    """Con_t ∧ Exh_t at some 1 ≤ t ≤ T−1 (an interior, isolated time) of a run obeying the full axiom."""
    return generates(run) and any(run[t][2] and exh(run[t]) for t in range(1, len(run) - 1))


N_FIND = 1000


def oy_attainment_isolated() -> None:
    """The remark after Cor Oy.3: Con ∧ Exh can hold at an isolated time (existence, found by search and shrunk)."""
    r = _find("oy_attainment_isolated", runs(), isolated_attainment, N_FIND)
    assert isolated_attainment(r)


PROPS.append(Prop("oy_attainment_isolated", "Remark after Cor Oy.3 (Con ∧ Exh attained at an interior time)",
                  N_FIND, "hypothesis.find over runs()", oy_attainment_isolated))


@st.composite
def weak_runs(draw: st.DrawFn, drop: str) -> Run:
    """Runs violating exactly one clause of the axiom, for mutation checks: 'res' (o may be in Res_{t+1}),
    'fresh' (o may already be on record), 'mono' (Obj may lose elements)."""
    sub = st.frozensets(st.integers(0, 3), max_size=4)
    t_max = draw(st.integers(1, 4))
    obj0 = draw(sub)
    states: list[State] = [(obj0, draw(sub), draw(st.booleans()))]
    for _ in range(t_max):
        obj, _, con = states[-1]
        new = obj | draw(sub)
        if drop == "mono":
            new = new - draw(sub)
        res = draw(sub)
        if con:
            o = draw(st.integers(0, 5))
            if drop != "fresh" and o in obj:
                o = max(obj | new) + 1
            new = new | {o}
            if drop != "res":
                res = res - {o}
        states.append((new, res, draw(st.booleans())))
    return tuple(states)


def violates_a(run: Run) -> bool:
    return any(run[t][2] and exh(run[t + 1]) for t in range(len(run) - 1))


def violates_b(run: Run) -> bool:
    return any(len(run[t][0]) < len(run[0][0]) + consensus_count(run, t) for t in range(len(run)))


def oy_mutation_res() -> None:
    """Dropping 'o ∉ Res_{t+1}' from the axiom breaks Oy.2(a): a violation must be found."""
    r = _find("oy_mutation_res", weak_runs("res"), violates_a, N_FIND)
    assert violates_a(r)


def oy_mutation_fresh() -> None:
    """Dropping 'o ∉ Obj_t' breaks Oy.2(b)."""
    r = _find("oy_mutation_fresh", weak_runs("fresh"), violates_b, N_FIND)
    assert violates_b(r)


def oy_mutation_mono() -> None:
    """Dropping 'Obj_t ⊆ Obj_{t+1}' breaks Oy.2(b)."""
    r = _find("oy_mutation_mono", weak_runs("mono"), violates_b, N_FIND)
    assert violates_b(r)


PROPS.append(Prop("oy_mutation_res", "Def Oy.1 clause o ∉ Res_{t+1} is needed for Oy.2(a) (mutation)", N_FIND,
                  "hypothesis.find over weakened runs", oy_mutation_res))
PROPS.append(Prop("oy_mutation_fresh", "Def Oy.1 clause o ∉ Obj_t is needed for Oy.2(b) (mutation)", N_FIND,
                  "hypothesis.find over weakened runs", oy_mutation_fresh))
PROPS.append(Prop("oy_mutation_mono", "Def Oy.1 clause Obj_t ⊆ Obj_{t+1} is needed for Oy.2(b) (mutation)", N_FIND,
                  "hypothesis.find over weakened runs", oy_mutation_mono))

# ----------------------------------------------------------------------------- Example Oy.4 and Proposition Oy.5

N_OY4 = 200


@cfg(N_OY4)
@given(st.integers(1, 6), st.frozensets(st.integers(0, 9), max_size=6), st.integers(0, 1))
def oy4_static(m: int, obj: frozenset[int], verdict: int) -> None:
    """Example Oy.4: the unanimous record without copying and with Res = Obj satisfies Con, Ind, Exh, so K ∈ F_σ."""
    v = [verdict] * m
    dep: frozenset[tuple[int, int]] = frozenset()
    res = obj
    con = len(set(v)) <= 1
    ind = not dep
    ex = res == obj
    assert con and ind and ex and res <= obj and all(a != b for a, b in dep)


PROPS.append(Prop("oy4_static", "Example Oy.4 (static record satisfies all three)", N_OY4,
                  "m ∈ [1,6], Obj ⊆ [0,9], verdict", oy4_static))

N_OY5 = 40


@cfg(N_OY5)
@given(st.integers(0, 13))
@example(0)
@example(10)
@example(11)
def oy5_minyan(k: int) -> None:
    """Prop Oy.5: with ℛ = {J : |J| ≥ 10}, (K, ℛ) is critically collectively feasible iff |K| = 10 (subsets enumerated)."""
    subs = all_subsets(range(k))
    full = frozenset(range(k))
    crit = len(full) >= 10 and not any(len(j) >= 10 for j in subs if j and j != full)
    assert crit == (k == 10)


PROPS.append(Prop("oy5_minyan", "Prop Oy.5 (minyan)", N_OY5, "|K| ∈ [0, 13], all subsets enumerated", oy5_minyan))

# ----------------------------------------------------------------------------- regressions for the examples found above

E: frozenset[int] = frozenset()
Z: frozenset[int] = frozenset({0})
REG_ATTAIN: Run = ((E, E, False), (E, E, True), (Z, E, False))
REG_RES: Run = ((E, E, True), (Z, Z, False))
REG_FRESH: Run = ((Z, E, True), (Z, E, False))
REG_MONO: Run = ((Z, E, False), (E, E, False))


def generates_weak(run: Run, drop: str) -> bool:
    """`Generates` with one clause removed: 'res' (o ∉ Res_{t+1}), 'fresh' (o ∉ Obj_t) or 'mono' (Obj_t ⊆ Obj_{t+1})."""
    for t in range(len(run) - 1):
        (o0, _, c0), (o1, r1, _) = run[t], run[t + 1]
        if drop != "mono" and not o0 <= o1:
            return False
        if c0 and not any((drop == "fresh" or o not in o0) and (drop == "res" or o not in r1) for o in o1):
            return False
    return True


N_REG = 1


@cfg(N_REG)
@given(st.just(0))
@example(0)
def oy_found_regressions(_: int) -> None:
    """The minimal examples found by hypothesis.find, kept as fixed regressions (checked independently of find)."""
    assert isolated_attainment(REG_ATTAIN)
    for run, drop, bad in ((REG_RES, "res", violates_a), (REG_FRESH, "fresh", violates_b), (REG_MONO, "mono", violates_b)):
        assert generates_weak(run, drop) and not generates(run) and bad(run)


PROPS.append(Prop("oy_found_regressions", "Regression: minimal examples from find (Oy)", N_REG,
                  "fixed @example runs", oy_found_regressions))
