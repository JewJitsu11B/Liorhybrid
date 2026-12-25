"""Specs of family F3, collective decision (lean/Custodes/Social/Voting.lean).

Kept out of specs.py so that the shared registry changes by one appended import only; this module adds its
specs and producers to `specs.SPECS` and `specs.PRODUCERS` when it is imported.

Data (every alternative is an integer in [0, n); a ballot lists alternatives best first):

    n          number of alternatives, 1..6
    ballots    nonempty list of ballots, each of length <= n
    counts     optional: one multiplicity (integer >= 0) per ballot; the profile is the expansion
               (`Profile.ofCounts`). 1 to 100 voters after expansion.

    Q.vote_condorcet_winner   x
    Q.vote_no_condorcet       defeaters  [[x, d], ...], the x distinct (one entry per alternative)
    Q.vote_plurality          winners    the exact winner set, distinct
    Q.vote_borda              winners, and optional scores (n integers >= 0, compared with the recomputed
                              Borda scores; a convenience, never used otherwise)
    Q.vote_copeland           winners
    Q.vote_manipulable        rule, [dictator], tiebreak, voter, misreport
    Q.vote_not_manipulable    rule, [dictator], tiebreak, voter

    rule       "plurality" | "borda" | "copeland" | "dictator"; `dictator` (a 0-based index into the
               expanded profile: a voter who exists) is present exactly when rule is "dictator"
    tiebreak   a ballot: the outcome is its first alternative that maximises the rule's score
    voter      0-based index into the expanded profile

The kernel decides on the data as written (Social/VotingData.lean): every number is emitted as a plain `Nat`, and
the profile, the winners, the defeaters, the orders and the dictator exist only with a proof that every
alternative is below n, that there is a voter, that the counts match the ballots, that no winner or defeater key
is written twice and that the dictator is a voter. The decoder tests the same things first, because it can name
the entry; no claim rests on its answer. It alone bounds the sizes (n, voters), which is a limit on the work, and
refuses what is no `Nat` at all, which Lean could not read. Whether each ballot, the tie-break order and the
misreport are permutations, whether the defeaters are complete and really defeat, whether the voter exists: all
of that is the kernel's too (`validB`, `setupB`, the checkers).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypedDict

from . import specs as _specs
from . import voting
from .schema import SchemaError, is_list
from .specs import Data, Produced, Spec, TypedSpec, as_written, lidx

V = "Custodes.Social.Voting."
MAX_N = voting.MAX_ALTERNATIVES
MAX_VOTERS = voting.MAX_VOTERS
RULES = ("plurality", "borda", "copeland", "dictator")


def _int(v: object, what: str, lo: int, hi: int) -> int:
    """A JSON integer (not a bool) with lo <= v <= hi."""
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise SchemaError(f"{what} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


def _alts(v: object, n: int, what: str, distinct: bool = False) -> list[int]:
    """A list of at most n alternatives, each an integer in [0, n)."""
    if not is_list(v) or len(v) > n:
        raise SchemaError(f"{what} must be a list of at most n = {n} alternatives")
    out = [_int(a, f"{what} entry", 0, n - 1) for a in v]
    if distinct and len(set(out)) != len(out):
        raise SchemaError(f"{what}: an alternative appears twice")
    return out


class ProfileD(TypedDict):
    n: int
    ballots: list[list[int]]
    counts: list[int] | None


def _profile(data: Data) -> ProfileD:
    n = _int(data.get("n"), "n", 1, MAX_N)
    raw = data.get("ballots")
    if not is_list(raw) or not 1 <= len(raw) <= MAX_VOTERS:
        raise SchemaError(f"ballots must be a list of 1 to {MAX_VOTERS} ballots")
    ballots = [_alts(b, n, f"ballots[{k}]") for k, b in enumerate(raw)]
    counts: list[int] | None = None
    if "counts" in data:
        c = data.get("counts")
        if not is_list(c) or len(c) != len(ballots):
            raise SchemaError("counts must give one multiplicity per ballot")
        counts = [_int(x, f"counts[{k}]", 0, MAX_VOTERS) for k, x in enumerate(c)]
        if sum(counts) > MAX_VOTERS:
            raise SchemaError(f"counts expand to {sum(counts)} voters; at most {MAX_VOTERS} are allowed")
        if sum(counts) < 1:
            raise SchemaError("counts expand to 0 voters; at least 1 is needed")
    return {"n": n, "ballots": ballots, "counts": counts}


def _lalts(v: Sequence[int]) -> str:
    return "[" + ", ".join(str(a) for a in v) + "]"


def _profile_def(p: ProfileD) -> list[str]:
    """P from the ballots as written; counts stay a list of their own, so Lean compares the two lengths."""
    n = p["n"]
    ballots = "[" + ", ".join(_lalts(b) for b in p["ballots"]) + "]"
    if p["counts"] is None:
        return as_written("P", f"{V}Profile {n}", "List (List Nat)", ballots, V + "profileOK", V + "profileOf", str(n))
    return [f"def P_t : List (List Nat) := {ballots}", f"def P_c : List Nat := {_lalts(p['counts'])}",
            f"theorem P_ok : {V}countedOK {n} P_t P_c = true := by decide +kernel",
            f"def P : {V}Profile {n} := {V}countedProfileOf {n} P_t P_c P_ok"]


def _order_def(name: str, n: int, v: Sequence[int]) -> list[str]:
    """A tie-break order or a misreport."""
    return as_written(name, f"{V}Ballot {n}", "List Nat", _lalts(v), V + "altsOK", V + "altsOf", str(n))


def _enc_profile(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None) -> Produced:
    out: Produced = {"n": n, "ballots": [list(b) for b in ballots]}
    if counts is not None:
        out["counts"] = list(counts)
    return out


def _producer_profile(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None
                      ) -> list[list[int]]:
    """The expanded profile, refusing what no certificate may state (the producer is strict; the kernel
    decides validity on its own)."""
    if not 1 <= n <= MAX_N:
        raise SchemaError(f"need 1 <= n <= {MAX_N}")
    try:
        P = voting.expand(ballots, counts)
    except ValueError as e:
        raise SchemaError(str(e)) from e
    if not 1 <= len(P) <= MAX_VOTERS or not all(voting.valid_ballot(b, n) for b in P):
        raise SchemaError(f"the profile must be 1 to {MAX_VOTERS} ballots, each a permutation of 0..{n - 1}")
    return P


# ---------------------------------------------------------------- Condorcet

class CondorcetD(ProfileD):
    x: int


class QVoteCondorcetWinner(TypedSpec[CondorcetD]):
    """x beats every other alternative by a strict majority (margins recomputed from the ballots)."""
    spec_id, field = "Q.vote_condorcet_winner", "Q"
    check = V + "checkCondorcetWinner P x"
    sound = V + "checkCondorcetWinner_sound P x"
    statement = V + "IsCondorcetWinner P x"

    def decode(self, data: Data) -> CondorcetD:
        p = _profile(data)
        return {**p, "x": _int(data.get("x"), "x", 0, p["n"] - 1)}

    def lean_defs(self, d: CondorcetD) -> list[str]:
        return [*_profile_def(d), f"def x : Fin {d['n']} := {lidx(d['x'])}"]

    @staticmethod
    def produce(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None = None,
                x: int | None = None) -> Produced:
        P = _producer_profile(n, ballots, counts)
        w = voting.condorcet_winner(P, n) if x is None else x
        if w is None or not 0 <= w < n or any(voting.margin(P, w, y) <= 0 for y in range(n) if y != w):
            raise SchemaError("no Condorcet winner" if w is None else f"{w} is not a Condorcet winner")
        return {**_enc_profile(n, ballots, counts), "x": w}


class NoCondorcetD(ProfileD):
    defeaters: list[tuple[int, int]]


def _defeaters(v: object, n: int) -> list[tuple[int, int]]:
    if not is_list(v) or not 1 <= len(v) <= n:
        raise SchemaError(f"defeaters must be a list of 1 to n = {n} [x, d] pairs")
    out: list[tuple[int, int]] = []
    for k, p in enumerate(v):
        if not is_list(p) or len(p) != 2:
            raise SchemaError(f"defeaters[{k}] must be an [x, d] pair")
        out.append((_int(p[0], f"defeaters[{k}] x", 0, n - 1), _int(p[1], f"defeaters[{k}] d", 0, n - 1)))
    xs = [x for x, _ in out]
    if len(set(xs)) != len(xs):
        raise SchemaError("defeaters: an alternative has two entries (the second would be silently ignored)")
    return out


class QVoteNoCondorcet(TypedSpec[NoCondorcetD]):
    """No alternative is a Condorcet winner. The witness names, for EVERY alternative x, a defeater d != x
    that beats or ties it; a majority cycle among some alternatives is not a witness."""
    spec_id, field = "Q.vote_no_condorcet", "Q"
    check = V + "checkNoCondorcet P w"
    sound = V + "checkNoCondorcet_sound P w"
    statement = V + "NoCondorcetWinner P"

    def decode(self, data: Data) -> NoCondorcetD:
        p = _profile(data)
        return {**p, "defeaters": _defeaters(data.get("defeaters"), p["n"])}

    def lean_defs(self, d: NoCondorcetD) -> list[str]:
        n = d["n"]
        pairs = ", ".join(f"({x}, {y})" for x, y in d["defeaters"])
        return [*_profile_def(d), f"def w_t : List (Nat × Nat) := [{pairs}]",
                f"theorem w_ok : {V}pairsOK {n} w_t = true := by decide +kernel",
                f"def w : Fin {n} → Fin {n} := {V}defeatersOfList ({V}pairsOf {n} w_t w_ok)"]

    @staticmethod
    def produce(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None = None,
                defeaters: Sequence[tuple[int, int]] | None = None) -> Produced:
        P = _producer_profile(n, ballots, counts)
        try:
            ds = voting.defeaters(P, n) if defeaters is None else [(int(x), int(y)) for x, y in defeaters]
        except ValueError as e:
            raise SchemaError(str(e)) from e
        if sorted(x for x, _ in ds) != list(range(n)) or any(
                d == x or not 0 <= d < n or voting.margin(P, x, d) > 0 for x, d in ds):
            raise SchemaError("the defeaters must give every alternative x a d != x with margin(x, d) <= 0")
        return {**_enc_profile(n, ballots, counts), "defeaters": [[x, y] for x, y in ds]}


# ---------------------------------------------------------------- winner sets of score rules

class WinnersD(ProfileD):
    winners: list[int]
    scores: list[int] | None


def _winners_d(data: Data, with_scores: bool) -> WinnersD:
    p = _profile(data)
    n = p["n"]
    scores: list[int] | None = None
    if with_scores and "scores" in data:
        s = data.get("scores")
        if not is_list(s) or len(s) != n:
            raise SchemaError(f"scores must list n = {n} integers")
        scores = [_int(x, f"scores[{k}]", 0, MAX_VOTERS * MAX_N) for k, x in enumerate(s)]
    return {**p, "winners": _alts(data.get("winners"), n, "winners", distinct=True), "scores": scores}


def _winner_defs(d: WinnersD) -> list[str]:
    n = d["n"]
    return [*_profile_def(d), *as_written("W", f"List (Fin {n})", "List Nat", _lalts(d["winners"]), V + "winnersOK",
                                          V + "winnersOf", str(n))]


def _produce_winners(rule: str, n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None,
                     winners: Sequence[int] | None) -> tuple[Produced, list[int]]:
    P = _producer_profile(n, ballots, counts)
    s = voting.scores((rule, 0), P, n)
    w = voting.winners(s) if winners is None else list(winners)
    if sorted(set(w)) != voting.winners(s) or len(set(w)) != len(w):
        raise SchemaError(f"{list(w)} is not the {rule} winner set {voting.winners(s)}")
    return {**_enc_profile(n, ballots, counts), "winners": w}, s


class QVotePlurality(TypedSpec[WinnersD]):
    """W is exactly the set of plurality winners (most first places); ties are the set itself."""
    spec_id, field = "Q.vote_plurality", "Q"
    check = V + "checkPlurality P W"
    sound = V + "plurality_sound P W"
    statement = "∀ a, a ∈ W ↔ " + V + "IsPluralityWinner P a"

    def decode(self, data: Data) -> WinnersD:
        return _winners_d(data, False)

    def lean_defs(self, d: WinnersD) -> list[str]:
        return _winner_defs(d)

    @staticmethod
    def produce(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None = None,
                winners: Sequence[int] | None = None) -> Produced:
        return _produce_winners("plurality", n, ballots, counts, winners)[0]


class QVoteBorda(TypedSpec[WinnersD]):
    """W is exactly the set of Borda winners (n - 1 - position points per ballot). The optional `scores`
    field is compared with the recomputed scores by the kernel and is never used otherwise."""
    spec_id, field = "Q.vote_borda", "Q"
    check = V + "checkBorda P W"
    sound = V + "borda_sound P W"
    statement = "∀ a, a ∈ W ↔ " + V + "IsBordaWinner P a"

    def decode(self, data: Data) -> WinnersD:
        return _winners_d(data, True)

    def lean_defs(self, d: WinnersD) -> list[str]:
        out = _winner_defs(d)
        if d["scores"] is not None:
            out.append(f"def sc : List Nat := {_lalts(d['scores'])}")
        return out

    def body(self, d: WinnersD) -> str:
        if d["scores"] is None:
            return super().body(d)
        defs = "\n".join(self.lean_defs(d))
        return (f"{defs}\n\ntheorem cert : ({self.check} && {V}checkBordaScores P sc) = true := by decide +kernel\n\n"
                f"theorem result : {self.statement} :=\n  {self.sound} (Bool.and_eq_true_iff.mp cert).1\n")

    @staticmethod
    def produce(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None = None,
                winners: Sequence[int] | None = None) -> Produced:
        out, s = _produce_winners("borda", n, ballots, counts, winners)
        return {**out, "scores": s}


class QVoteCopeland(TypedSpec[WinnersD]):
    """W is exactly the set of Copeland winners (pairwise majority wins minus losses)."""
    spec_id, field = "Q.vote_copeland", "Q"
    check = V + "checkCopeland P W"
    sound = V + "copeland_sound P W"
    statement = "∀ a, a ∈ W ↔ " + V + "IsCopelandWinner P a"

    def decode(self, data: Data) -> WinnersD:
        return _winners_d(data, False)

    def lean_defs(self, d: WinnersD) -> list[str]:
        return _winner_defs(d)

    @staticmethod
    def produce(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None = None,
                winners: Sequence[int] | None = None) -> Produced:
        return _produce_winners("copeland", n, ballots, counts, winners)[0]


# ---------------------------------------------------------------- manipulation

class ManipD(ProfileD):
    rule: str
    dictator: int
    tiebreak: list[int]
    voter: int


class ManipWD(ManipD):
    misreport: list[int]


def _manip(data: Data) -> ManipD:
    p = _profile(data)
    n = p["n"]
    rule = data.get("rule")
    if not isinstance(rule, str) or rule not in RULES:
        raise SchemaError(f"rule must be one of {list(RULES)}, got {rule!r}")
    if (rule == "dictator") != ("dictator" in data):
        raise SchemaError("the key dictator must be present exactly when rule is dictator")
    voters = len(p["ballots"]) if p["counts"] is None else sum(p["counts"])
    j = _int(data.get("dictator"), "dictator", 0, voters - 1) if rule == "dictator" else 0
    return {**p, "rule": rule, "dictator": j, "tiebreak": _alts(data.get("tiebreak"), n, "tiebreak"),
            "voter": _int(data.get("voter"), "voter", 0, MAX_VOTERS - 1)}


def _manip_defs(d: ManipD) -> list[str]:
    if d["rule"] == "dictator":
        rule = [f"theorem r_ok : {d['dictator']} < P.length := by decide +kernel",
                f"def r : {V}Rule := {V}dictatorOf P {d['dictator']} r_ok"]
    else:
        rule = [f"def r : {V}Rule := .{d['rule']}"]
    return [*_profile_def(d), *rule, *_order_def("t", d["n"], d["tiebreak"]), f"def i : Nat := {d['voter']}"]


def _manip_setup(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None, rule: str,
                 tiebreak: Sequence[int], voter: int, dictator: int | None
                 ) -> tuple[list[list[int]], voting.Rule, Produced]:
    P = _producer_profile(n, ballots, counts)
    if rule not in RULES or (rule == "dictator") != (dictator is not None):
        raise SchemaError("rule must be plurality, borda, copeland, or dictator with its index")
    if not voting.valid_ballot(tiebreak, n) or not 0 <= voter < len(P):
        raise SchemaError("the tie-break order must be a permutation and the voter must exist")
    out: Produced = {**_enc_profile(n, ballots, counts), "rule": rule}
    if dictator is not None:
        if not 0 <= dictator < len(P):
            raise SchemaError("dictator index out of range")
        out["dictator"] = dictator
    out.update({"tiebreak": list(tiebreak), "voter": voter})
    return P, (rule, 0 if dictator is None else dictator), out


class QVoteManipulable(TypedSpec[ManipWD]):
    """Voter i gains by the stated misreport under rule r made resolute by the tie-break order t: one
    profile, one voter, one rule. Never that the rule is manipulable in general."""
    spec_id, field = "Q.vote_manipulable", "Q"
    check = V + "checkManipulation r t P i m"
    sound = V + "manipulation_sound r t P i m"
    statement = V + "Manipulable r t P i"

    def decode(self, data: Data) -> ManipWD:
        d = _manip(data)
        return {**d, "misreport": _alts(data.get("misreport"), d["n"], "misreport")}

    def lean_defs(self, d: ManipWD) -> list[str]:
        return _manip_defs(d) + _order_def("m", d["n"], d["misreport"])

    @staticmethod
    def produce(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None, rule: str,
                tiebreak: Sequence[int], voter: int, dictator: int | None = None,
                misreport: Sequence[int] | None = None) -> Produced:
        P, r, out = _manip_setup(n, ballots, counts, rule, tiebreak, voter, dictator)
        m = voting.manipulation(r, tiebreak, P, n, voter) if misreport is None else list(misreport)
        if m is None or not voting.valid_ballot(m, n) or not voting.gain(r, tiebreak, P, n, voter, m):
            raise SchemaError("no beneficial misreport" if m is None else f"{m} is not a beneficial misreport")
        return {**out, "misreport": m}


class QVoteNotManipulable(TypedSpec[ManipD]):
    """No valid misreport of voter i gives an outcome voter i strictly prefers (exhaustive over the n!
    ballots in the kernel). That profile and that voter only."""
    spec_id, field = "Q.vote_not_manipulable", "Q"
    check = V + "checkNoManipulation r t P i"
    sound = V + "noManipulation_sound r t P i"
    statement = V + "NotManipulable r t P i"

    def decode(self, data: Data) -> ManipD:
        return _manip(data)

    def lean_defs(self, d: ManipD) -> list[str]:
        return _manip_defs(d)

    @staticmethod
    def produce(n: int, ballots: Sequence[Sequence[int]], counts: Sequence[int] | None, rule: str,
                tiebreak: Sequence[int], voter: int, dictator: int | None = None) -> Produced:
        P, r, out = _manip_setup(n, ballots, counts, rule, tiebreak, voter, dictator)
        m = voting.manipulation(r, tiebreak, P, n, voter)
        if m is not None:
            raise SchemaError(f"voter {voter} gains by reporting {m}")
        return out


SPECS: dict[str, Spec] = {s.spec_id: s for s in (
    QVoteCondorcetWinner(), QVoteNoCondorcet(), QVotePlurality(), QVoteBorda(), QVoteCopeland(),
    QVoteManipulable(), QVoteNotManipulable())}
PRODUCERS: dict[str, Callable[..., Produced]] = {
    "Q.vote_condorcet_winner": QVoteCondorcetWinner.produce, "Q.vote_no_condorcet": QVoteNoCondorcet.produce,
    "Q.vote_plurality": QVotePlurality.produce, "Q.vote_borda": QVoteBorda.produce,
    "Q.vote_copeland": QVoteCopeland.produce, "Q.vote_manipulable": QVoteManipulable.produce,
    "Q.vote_not_manipulable": QVoteNotManipulable.produce}

_specs.SPECS.update(SPECS)
_specs.PRODUCERS.update(PRODUCERS)
