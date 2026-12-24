#!/usr/bin/env python3
"""Write the decision corpus of the imaging part (v0.1.9 step 11): python/corpus/imaging_decision/<name>.json (the
certificate, by the untrusted producers of custodes_cert) and <name>.meta.toml (provenance, outside the hashed certificate).

    python python/gen_imaging_decision_corpus.py [--check]

--check regenerates in memory and prints `STALE <file>` for each file that differs, is missing or does not belong to the
folder. ENTRIES states by hand what each producer must find; a producer that finds something else stops the run.

Every number is declared here and measured nowhere. No new kind of certificate is used:

  a limit on the error    Q.mod_conditional. The points 0, 1, 2 are the qualities 70, 80, 90. The largest error of a format is
                          declared at 70 and at 90 and asked for at 80. The one assumption is that the error does not rise with
                          the quality: d(p, q) = 0 if quality p is at most quality q, else infinity
  two formats             Q.mod_contrast, with one such table for each format
  three criteria          Q.game_pareto_dominated and Q.game_pareto_efficient. The game is only a way of writing the table of
                          costs: each criterion is a player, a payoff is minus the cost, the first player picks the setting and
                          the other two have one strategy each

`accept` says that the error is above the threshold. For a limit on the error the good answer is therefore `reject`, and every
claim about an error says so.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import schema, specs  # noqa: E402

OUT = Path(__file__).resolve().parent / "corpus" / "imaging_decision"

QUALITIES = (70, 80, 90)
ASKED = 1                                                       # the point in question: quality 80
FORMATS = {"A": {0: 12, 2: 5}, "B": {0: 9, 2: 3}}               # point -> declared largest error in gray levels
CRITERIA = (("error", "gray levels"), ("size", "kilobytes"), ("decode time", "milliseconds"))
COSTS = ((5, 120, 8), (5, 90, 8), (3, 150, 12))                 # the settings p0, p1, p2, in the order of CRITERIA


class Entry(NamedTuple):
    name: str
    spec_id: str
    about: str                   # the format or formats, or the setting
    tau: int | None
    verdict: str
    found: dict[str, object]     # what the producer must find besides the verdict


COND, CONTRAST = "Q.mod_conditional", "Q.mod_contrast"
AT_A: dict[str, object] = {"L": "5", "U": "12"}
AT_B: dict[str, object] = {"L": "3", "U": "9"}
AT_BOTH: dict[str, object] = {"L1": "5", "U1": "12", "L2": "3", "U2": "9"}
WORD = {"Q.game_pareto_dominated": "dominated", "Q.game_pareto_efficient": "efficient"}
ENTRIES = [
    Entry("format_a_abstain", COND, "A", 8, "abstain", AT_A),
    Entry("format_a_accept", COND, "A", 4, "accept", AT_A),
    Entry("format_a_reject", COND, "A", 13, "reject", AT_A),
    Entry("format_b_reject", COND, "B", 10, "reject", AT_B),
    Entry("formats_contrast_abstain", CONTRAST, "AB", 0, "abstain", AT_BOTH),
    Entry("formats_contrast_tie", CONTRAST, "AB", 9, "abstain", AT_BOTH),
    Entry("formats_contrast_reject", CONTRAST, "AB", 10, "reject", AT_BOTH),
    Entry("pareto_dominated", "Q.game_pareto_dominated", "0", None, "dominated", {"q": [1, 0, 0]}),
    Entry("pareto_efficient", "Q.game_pareto_efficient", "2", None, "efficient", {}),
]

SCOPE = ("for the stated numbers and the stated assumption only; the numbers are declared, not measured, and no real format is "
         "meant")
FALLING = ("the largest error does not rise with the quality (d(p, q) = 0 if quality p is at most quality q, else infinity; the "
           "points 0, 1, 2 are the qualities 70, 80, 90), which a real encoder can violate")
APART = "; the two formats are independent extension problems"
AS_A_GAME = ("the costs of the three settings are inputs, the decode times too, and none is proved; the game is only a way of "
             "writing the table: the criteria error, size and decode time are the players, each payoff is minus the cost, the "
             "first player picks the setting and the other two have one strategy each")


# ------------------------------------------------------------------------------------------- the certificates

def stratum(fmt: str) -> tuple[list[list[F | None]], list[int], list[F]]:
    n = range(len(QUALITIES))
    at = FORMATS[fmt]
    return [[F(0) if QUALITIES[p] <= QUALITIES[q] else None for q in n] for p in n], list(at), [F(v) for v in at.values()]


def arguments(e: Entry) -> tuple[object, ...]:
    if e.spec_id == COND:
        return (*stratum(e.about), ASKED, F(e.tau or 0))
    if e.spec_id == CONTRAST:
        return (*map(stratum, e.about), ASKED, F(e.tau or 0))
    payoffs = [[F(-c) for c in criterion] for criterion in zip(*COSTS, strict=True)]
    return [len(COSTS), 1, 1], payoffs, [int(e.about), 0, 0]


def produced(e: Entry) -> schema.Cert:
    """The certificate, when the producer finds what the entry states."""
    try:
        cert = specs.produce(e.spec_id, *arguments(e))
    except schema.SchemaError as err:
        raise SystemExit(f"{e.name}: the producer refuses: {err}: record this as a finding, do not overwrite it") from err
    want = {"verdict": e.verdict, **e.found}
    found = {k: cert["data"].get(k, WORD.get(e.spec_id)) for k in want}      # the dominance kinds hold no verdict word
    if found != want:
        raise SystemExit(f"{e.name}: the producer found {found}, stated is {want}: record this as a finding, do not overwrite it")
    return cert


# ------------------------------------------------------------------------------------------- the claims

def given(fmt: str) -> str:
    return " and ".join(f"{v} at quality {QUALITIES[p]}" for p, v in FORMATS[fmt].items())


def limit_claim(e: Entry) -> str:
    lo, up, tau = F(str(e.found["L"])), F(str(e.found["U"])), F(e.tau or 0)
    says = {"accept": (tau < lo, f"It is above the threshold {tau}: accept."),
            "reject": (up < tau, f"It is below the threshold {tau}: reject."),
            "abstain": (lo < tau < up, f"It can lie on either side of the threshold {tau}: abstain.")}
    return (f"With the declared largest errors {given(e.about)}, the largest error of format {e.about} at quality "
            f"{QUALITIES[ASKED]} lies between {lo} and {up} gray levels. {true(e, *says[e.verdict])} Here accept means that the "
            "error is above the threshold, so for a limit on the error the good answer is reject.")


def contrast_claim(e: Entry) -> str:
    l1, u1, l2, u2 = (F(str(e.found[k])) for k in ("L1", "U1", "L2", "U2"))
    tau, a, b = F(e.tau or 0), e.about[0], e.about[1]
    tie = u1 == l2 + tau
    says = {"reject": (u1 < l2 + tau, f"Even the largest value for {a} is below the smallest one for {b} plus the threshold {tau}, "
                                      f"{u1} < {l2} + {tau}: reject."),
            "abstain": (tie or l1 - u2 < tau < u1 - l2,
                        f"The largest value for {a} is the smallest one for {b} plus the threshold {tau}, {u1} = {l2} + {tau}, and "
                        "equality at the threshold abstains: abstain." if tie else
                        f"The difference can lie on either side of the threshold {tau}: abstain.")}
    return (f"With the declared largest errors {given(a)} for format {a}, and {given(b)} for format {b}, the largest error at "
            f"quality {QUALITIES[ASKED]} lies between {l1} and {u1} gray levels for {a} and between {l2} and {u2} for {b}. "
            f"{true(e, *says[e.verdict])} Here accept means that the error of {a} is above that of {b} by more than the threshold, "
            "so for a limit on this difference the good answer is reject.")


def costs(p: int) -> str:
    return ", ".join(f"{name} {c} {unit}" for (name, unit), c in zip(CRITERIA, COSTS[p], strict=True))


def worse(p: int, q: int) -> str:
    """The criteria in which setting p costs more than setting q."""
    return " and ".join(name for (name, _), a, b in zip(CRITERIA, COSTS[p], COSTS[q], strict=True) if a > b)


def choice_claim(e: Entry) -> str:
    p = int(e.about)
    if e.verdict == "dominated":
        q = e.found["q"]
        assert isinstance(q, list) and isinstance(q[0], int)
        better = true(e, not worse(q[0], p) and bool(worse(p, q[0])), worse(p, q[0]))
        return (f"The setting p{p} ({costs(p)}) is dominated by the setting p{q[0]} ({costs(q[0])}): p{q[0]} is worse in nothing "
                f"and better in {better}. Here an accepted certificate means that p{p} can be left out of the choice.")
    others = [q for q in range(len(COSTS)) if q != p]
    each = " and ".join(f"p{q} ({costs(q)}) is worse in {worse(q, p)}" for q in others)
    return (f"The setting p{p} ({costs(p)}) is dominated by neither of the other two: "
            f"{true(e, all(worse(q, p) for q in others), each)}. Here an accepted certificate means that p{p} stays in the choice, "
            "not that it is the best one.")


def true(e: Entry, holds: bool, text: str) -> str:
    if not holds:
        raise SystemExit(f"{e.name}: this sentence of the claim is not true: {text}")
    return text


# ------------------------------------------------------------------------------------------- the files

def toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render(e: Entry) -> tuple[str, str]:
    cert = produced(e)
    if e.spec_id in (COND, CONTRAST):
        claim = limit_claim(e) if e.spec_id == COND else contrast_claim(e)
        assumptions, units = FALLING + (APART if e.spec_id == CONTRAST else ""), "error and threshold: gray levels; quality: no unit"
    else:
        claim, assumptions, units = choice_claim(e), AS_A_GAME, "; ".join(f"{name}: {unit}" for name, unit in CRITERIA)
    side = {"spec_id": e.spec_id, "source": "constructed", "citation_status": "constructed", "assumptions": assumptions,
            "claim": claim, "scope": SCOPE, "expected": "ACCEPT", "expected_verdict": e.verdict, "e_source": "declared",
            "units": units}
    head = f"# provenance for {e.name}.json (not part of the hashed certificate)\n"
    return (json.dumps(cert, indent=1, ensure_ascii=False) + "\n",
            head + "".join(f"{k} = {toml_str(v)}\n" for k, v in side.items()))


def main(argv: list[str]) -> int:
    check = "--check" in argv
    files: dict[str, str] = {}
    for e in ENTRIES:
        files[f"{e.name}.json"], files[f"{e.name}.meta.toml"] = render(e)
    stale: list[str] = []
    if check:
        stale += [n for n, text in files.items() if not (OUT / n).is_file() or (OUT / n).read_bytes() != text.encode("utf-8")]
        stale += sorted(p.name for p in OUT.glob("*") if p.name not in files)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for n, text in files.items():
            (OUT / n).write_text(text, encoding="utf-8", newline="\n")
    for name in stale:
        print(f"STALE {name}")
    print(f"{len(ENTRIES)} fixtures {'checked' if check else 'written'} in {OUT}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
