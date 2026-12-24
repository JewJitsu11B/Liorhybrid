#!/usr/bin/env python3
"""Independent exact re-check of the exposure effects and published claims in python/corpus/exposure: does each certificate hold
the data, the rule and the question that its sidecar states, and is its answer what these force?

No code is shared with the generator, the producers (custodes_cert) or python/check_moderation.py, which uses the formula for
the bands. Here the table of the rule and the observations are built from the words of the sidecar and compared with the
certificate, and each band is found by listing:

  units             whole numbers, or quarters where a quarter occurs: the common denominator of the rule and the observations
  fits              a judgment on all points that takes the observed values and exceeds its value at another point by no more
                    than the rule allows
  band              the least and the greatest value at the asked point over all judgments that fit, up to a cap; listed again
                    with the next cap, and if the greatest value moves with the cap there is no upper end
  answer            accept when the first band lies above the second by more than tau, reject when it lies below that,
                    otherwise abstain; one group is compared with 0. Equality abstains
  words             the numbers of the rule in words, the last sentence of the claim, which holds all its numbers, the first
                    sentences of the scope, and that an entry with a rule calls itself constructed

A claim that states no rule for other settings may not come with one in its certificate (`rule_not_stated`).

    python python/check_exposure.py
"""
from __future__ import annotations

import copy
import json
import math
import re
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib

    def read_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:
    def read_toml(text: str) -> dict[str, Any]:
        raise RuntimeError(f"reading a sidecar ({len(text)} characters) needs Python 3.11 or newer (tomllib)")

CORPUS = Path(__file__).resolve().parent / "corpus" / "exposure"

Rule = list[list[Fraction | None]]                   # Rule[v][u]: by how much the value at u may exceed that at v; None is no limit
Band = tuple[Fraction, Fraction | None]              # None: no upper end
Entry = tuple[dict[str, Any], dict[str, Any]]        # a sidecar and its certificate

KEYS = {"spec_id", "source", "citation_status", "assumptions", "claim", "scope", "expected", "expected_verdict", "points", "rule",
        "rule_limit", "first", "asked_at", "tau"}
CLAIM_KEYS, NO_KEYS = {"unit", "context"}, set[str]()
KINDS = {"Q.mod_conditional": {"n", "x", "tau", "stratum", "L", "U", "verdict"},
         "Q.mod_contrast": {"n", "x", "tau", "strata", "L1", "U1", "L2", "U2", "verdict"}}
SCOPE = "This is about the stated numbers and the stated rule only: it does not say that the technique works or that it does not work. "
CLAIM_SCOPE = "The claim gives a result for its own setting and no rule for others; an abstain is not evidence against it. "
ZERO: Band = (Fraction(0), Fraction(0))
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


class Refused(Exception):
    """The named reason an entry is refused."""


def need(cond: bool, why: str) -> None:
    if not cond:
        raise Refused(why)


# ------------------------------------------------------------------------------------------- the sidecar read

def number(text: str) -> Fraction:
    value = Fraction(text)
    if str(value) != text or value < 0:
        raise ValueError(f"not a number at least 0 in lowest terms: {text!r}")
    return value


def rule_of(text: str, n: int) -> Rule:
    limit = None if text == "none" else number(text.removesuffix(" per step"))
    steps = text.endswith(" per step")
    return [[Fraction(0) if u == v else limit if limit is None or not steps else limit * abs(u - v) for u in range(n)] for v in range(n)]


def observed(lines: list[str], n: int) -> dict[int, Fraction]:
    out = {int(point): number(value) for point, value in (line.split(": ") for line in lines)}
    if [f"{p}: {v}" for p, v in out.items()] != lines or not out or not set(out) <= set(range(n)):
        raise ValueError(f"not observations at different points: {lines}")
    return out


# ------------------------------------------------------------------------------------------- the bands by listing

def values(rule: list[list[int | None]], seen: dict[int, int], at: int, cap: int) -> set[int]:
    """The values at the point `at` over every judgment in whole numbers up to `cap` that fits."""
    n = len(rule)
    limits = [(u, v, d) for v in range(n) for u in range(n) if (d := rule[v][u]) is not None]
    choices = [[seen[p]] if p in seen else range(cap + 1) for p in range(n)]
    return {g[at] for g in product(*choices) if all(g[u] <= g[v] + d for u, v, d in limits)}


def band(rule: Rule, seen: dict[int, Fraction], at: int) -> Band | None:
    """The least and the greatest value, or None when no judgment fits."""
    given = [d for row in rule for d in row if d is not None]
    unit = math.lcm(*(x.denominator for x in (*given, *seen.values())))
    whole = [[None if d is None else int(d * unit) for d in row] for row in rule]
    points = {p: int(v * unit) for p, v in seen.items()}
    cap = int((max(seen.values()) + max(given)) * unit) + 1        # above every upper end that there is
    low, high = values(whole, points, at, cap), values(whole, points, at, cap + 1)
    if not low:
        return None
    return Fraction(min(low), unit), None if max(high) > max(low) else Fraction(max(low), unit)


def answer(first: Band, second: Band, tau: Fraction) -> str:
    if second[1] is not None and second[1] + tau < first[0]:
        return "accept"
    if first[1] is not None and first[1] < second[0] + tau:
        return "reject"
    return "abstain"


# ------------------------------------------------------------------------------------------- one entry

def same(a: object, b: object) -> bool:
    """Equal as written in JSON: 1, 1.0, true and "1" are four different things."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def written(value: Fraction | None) -> str:
    return "inf" if value is None else str(value)


def sentence(at: int, bands: list[Band], tau: Fraction, verdict: str) -> str:
    """The last sentence of a claim, as it has to be."""
    span = [f"{lo} to {'infinity' if hi is None else hi}" for lo, hi in bands]
    one = len(bands) == 1
    text = f"At point {at} every judgment that fits lies in " + (span[0] if one else "{} for the first group and in {} for the second".format(*span))
    what = "a value" if one else "a lead of the first over the second"
    more, less = f"of more than {tau}", f"of less than {tau}"
    end = f"neither {what} {more} nor one {less}" if verdict == "abstain" else f"{what} {more if verdict == 'accept' else less}"
    return f"{text}: {end} is forced."


def decide(side: dict[str, Any], cert: dict[str, Any]) -> None:
    """Raises Refused with a named reason, or returns when every statement of the entry holds."""
    kind = side["spec_id"]
    need(kind in KINDS and (cert["schema"], cert["spec_id"], cert["field"]) == ("custodes.cert/1", kind, "Q"), f"kind_mismatch: {kind} and {cert['spec_id']}")
    names = ["first"] if kind == "Q.mod_conditional" else ["first", "second"]
    silent = side["rule"] == "none stated"
    keys = KEYS | set(names) | (CLAIM_KEYS if silent else NO_KEYS)
    need(set(side) == keys, f"keys_mismatch: {sorted(set(side) ^ keys)} in the sidecar")
    need(set(cert) == {"schema", "spec_id", "field", "data", "sha256"}, f"keys_mismatch: {sorted(cert)} in the certificate")
    data = cert["data"]
    need(set(data) == KINDS[kind], f"keys_mismatch: {sorted(set(data) ^ KINDS[kind])} in the certificate")
    groups = [data["stratum"]] if len(names) == 1 else data["strata"]

    far = [d for g in groups for v, row in enumerate(g["d"]) for u, d in enumerate(row) if u != v and d != "inf"]
    need(not silent or (side["rule_limit"] == "none" and not far), f"rule_not_stated: limits {side['rule_limit']}, {far[:2]} for a claim without a rule")
    limit = side["rule_limit"]
    most = limit.removesuffix(" per step")
    need(silent or (re.findall(r"[\d/]+", side["rule"]) == [most] and f"at most {most}" in side["rule"] and ("per further" in side["rule"]) == limit.endswith(" per step")),
         f"rule_mismatch: {limit} is not the rule in words")
    n, at, tau = len(side["points"]), int(side["asked_at"]), number(side["tau"])
    need(all(text.startswith(f"{p}: ") for p, text in enumerate(side["points"])), "data_mismatch: points not numbered from 0")
    rule = rule_of(limit, n)
    seen = [observed(side[name], n) for name in names]
    need(not silent or (tau == 0 and {v for s in seen for v in s.values()} <= {0, 1}), "number_added: a claim has 0, 1 and tau 0 only")

    stated = {"n": n, "x": at, "tau": side["tau"], "groups": [
        {"d": [[written(d) for d in row] for row in rule], "pts": list(s), "vals": [str(v) for v in s.values()]} for s in seen]}
    for key, value in stated.items():
        got = groups if key == "groups" else data[key]
        need(same(got, value), f"data_mismatch: {key} is not what the sidecar states")
    need(side["asked_at"] == str(at) and 0 <= at < n, f"data_mismatch: no point {side['asked_at']}")

    found = [band(rule, s, at) for s in seen]
    bands = [b for b in found if b is not None]
    need(len(bands) == len(found), f"inconsistent: no judgment fits the observations of group {found.index(None) + 1 if None in found else 0}")
    for name, value in zip(("L", "U") if len(names) == 1 else ("L1", "U1", "L2", "U2"), [end for b in bands for end in b], strict=True):
        need(same(data[name], written(value)), f"bound_mismatch: {name} is {data[name]}, listed {written(value)}")
    verdict = answer(bands[0], bands[1] if len(bands) == 2 else ZERO, tau)
    need(data["verdict"] == verdict, f"verdict_mismatch: {data['verdict']} in the certificate, decided {verdict}")
    need(side["expected_verdict"] == verdict and side["expected"] == "ACCEPT", f"verdict_mismatch: {side['expected_verdict']} in the sidecar, decided {verdict}")

    last = sentence(at, bands, tau, verdict)
    need(side["claim"].endswith(" " + last), f"claim_mismatch: the claim does not end with: {last}")
    need(side["scope"].startswith(SCOPE + CLAIM_SCOPE if silent else SCOPE), "scope_mismatch: the scope does not begin with its sentences")
    need(silent or (side["source"], side["citation_status"]) == ("constructed", "constructed"), "source_mismatch: an entry with a rule is constructed and says so")
    need(not re.search(r"\d", side["claim"].removesuffix(last) + side["assumptions"]), "claim_mismatch: a number before the last sentence or in the assumptions")


def recheck(side: dict[str, Any], cert: dict[str, Any]) -> str | None:
    """None when the entry holds, else its named reason."""
    try:
        decide(side, cert)
    except Refused as e:
        return str(e)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        return f"malformed: {type(e).__name__}: {e}"
    return None


# ------------------------------------------------------------------------------------------- the false entries

# (name, what is wrong, named reason, (entry of the corpus, its changes)). A change of the certificate names the path below its
# data, a change of the sidecar begins with `sidecar.`. The first three fields are read by tools/audit/feature_audit.py. The
# last two leave a true certificate, which answers another question than the sidecar: no check of the certificate alone sees it.
PLANTED: list[tuple[str, str, str, tuple[str, dict[str, object]]]] = [
    ("interval_too_narrow", "upper_end_4_leaves_out_the_judgment_5", "bound_mismatch", ("exposed_abstain", {"U": "4"})),
    ("straddle_called_accept", "3_and_5_both_fit_at_threshold_4", "verdict_mismatch", ("exposed_abstain", {"verdict": "accept"})),
    ("tie_called_accept", "2_plus_1_is_3", "verdict_mismatch", ("contrast_tie", {"verdict": "accept"})),
    ("claim_without_rule_accepted", "effect_carried_to_another_setting", "verdict_mismatch", ("claim_two_groups_abstain", {"verdict": "accept"})),
    ("observations_against_rule", "3_and_9_over_four_exposures", "inconsistent",
     ("exposed_accept", {"stratum.vals": ["3", "9"], "sidecar.first": ["0: 3", "4: 9"]})),
    ("groups_exchanged", "control_over_exposed", "data_mismatch",
     ("contrast_accept", {"strata.0.pts": [1, 3], "strata.0.vals": ["1", "1"], "strata.1.pts": [0, 4], "strata.1.vals": ["3", "5"],
                          "L1": "0", "U1": "2", "L2": "3", "U2": "5", "verdict": "reject"})),
    ("rule_added_silently", "limit_of_a_quarter_that_the_claim_does_not_state", "rule_not_stated",
     ("claim_two_groups_abstain", {"strata.0.d": [["0", "1/4"], ["1/4", "0"]], "strata.1.d": [["0", "1/4"], ["1/4", "0"]],
                                   "L1": "3/4", "U1": "5/4", "L2": "0", "U2": "1/4", "verdict": "accept"}))]


def stems(ending: str) -> set[str]:
    return {p.name.removesuffix(ending) for p in CORPUS.glob(f"*{ending}")}


def corpus() -> dict[str, Entry]:
    """The certificates that have a sidecar; `main` names every file that is alone."""
    return {stem: (read_toml((CORPUS / f"{stem}.meta.toml").read_text(encoding="utf-8")), json.loads((CORPUS / f"{stem}.json").read_text(encoding="utf-8")))
            for stem in sorted(stems(".json") & stems(".meta.toml"))}


def altered(entry: Entry, changes: dict[str, object]) -> Entry:
    """A copy of the entry with some fields replaced."""
    side, cert = copy.deepcopy(entry)
    for path, value in changes.items():
        way: list[Any] = [int(step) if step.isdigit() else step for step in path.split(".")]
        at: Any = side if way[0] == "sidecar" else cert["data"]
        for step in way[way[0] == "sidecar":-1]:
            at = at[step]
        at[way[-1]] = value
    return side, cert


def main() -> None:
    entries = corpus()
    alone = sorted(stems(".json") ^ stems(".meta.toml"))
    ok(not alone and len(entries) == 10, f"ten certificates, each with its sidecar: {len(entries)}, alone {alone}")
    ok(len({(side["spec_id"], side["expected_verdict"]) for side, _ in entries.values()}) == 6, "each answer occurs in both kinds")
    for stem, (side, cert) in entries.items():
        why = recheck(side, cert)
        ok(why is None, f"{stem}: {why}")

    # what the texts of the corpus say beside their own certificate
    steps, exposed, control = rule_of("1 per step", 5), observed(["0: 3", "4: 5"], 5), observed(["1: 1", "3: 1"], 5)
    a, b = band(steps, exposed, 2), band(steps, control, 2)
    ties = [answer(x, y, Fraction(t)) for x, y in ((a, ZERO), (a, b)) for t in ("5/2", "3", "5", "11/2")] if a and b else []
    ok(ties == ["accept", "abstain", "abstain", "reject", "abstain", "abstain", "abstain", "reject"], f"equality abstains at both ends: {ties}")
    one, none = {0: Fraction(1)}, {0: Fraction(0)}
    for limit, at, over, back, what in (("none", 0, "accept", "reject", "the reported setting"), ("none", 1, "abstain", "abstain", "another setting"),
                                        ("1/4", 1, "accept", "reject", "another setting, limit 1/4"), ("1/2", 1, "abstain", "abstain", "another setting, limit 1/2")):
        a, b = band(rule_of(limit, 2), one, at), band(rule_of(limit, 2), none, at)
        got = (answer(a, b, Fraction(0)), answer(b, a, Fraction(0))) if a and b else None
        ok(got == (over, back), f"{what}: the claim and its opposite get {got}")

    for name, how, want, (stem, changes) in PLANTED:
        why = recheck(*altered(entries[stem], changes)) if stem in entries else "no such entry"
        ok(why is not None and why.startswith(want + ":"), f"planted {name}/{how}: expected {want}, got {why}")
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 and npass else 1)


if __name__ == "__main__":
    main()
