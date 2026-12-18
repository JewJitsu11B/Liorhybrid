#!/usr/bin/env python3
"""Write the marginal-problem corpus: python/corpus/marginal/<name>.json (the certificate, produced by the
untrusted producer custodes_cert.marginal through custodes_cert.specs_marginal) and <name>.meta.toml
(provenance, outside the hashed certificate).

    python python/gen_marginal_corpus.py [--check]

--check regenerates in memory and fails if any file on disk differs. Every fixture states the value or
verdict it expects (`expected_value`, `expected_verdict`); a producer that finds another stops the run, so a
disagreement is seen rather than overwritten.

Settings (binary variables; joint cell g = sum of value_i 2^i):

* 60 / 40: P(A) = 3/5, P(B) = 2/5; P(A and B) in [0, 2/5] (Frechet), P(A or B) in [3/5, 1].
* Three margins 3/5, 2/5, 7/10: P(A and B and C) in [0, 2/5].
* XOR: X, Y, Z fair with every pair independent. P(X = Y = Z = 1) is 1/8 under independence, 0 when
  Z = X xor Y, 1/4 under odd parity: the range is [0, 1/4]; adding the three-way table collapses it.
* Specker's triangle: X = Y, Y = Z, X != Z each with certainty: no joint (Vorob'ev, Specker).
* Two tables that disagree on their shared variable: no joint.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import specs  # noqa: E402

OUT = Path(__file__).resolve().parent / "corpus" / "marginal"

H = F(1, 2)
Q = F(1, 4)
AR2 = [2, 2]
SC2 = [[0], [1]]
T64 = [[F(2, 5), F(3, 5)], [F(3, 5), F(2, 5)]]
BOTH2 = [F(0), F(0), F(0), F(1)]
EITHER2 = [F(0), F(1), F(1), F(1)]
AR3 = [2, 2, 2]
SC3 = [[0], [1], [2]]
T3 = [[F(2, 5), F(3, 5)], [F(3, 5), F(2, 5)], [F(3, 10), F(7, 10)]]
ALL3 = [F(0)] * 7 + [F(1)]
PAIRS = [[0, 1], [1, 2], [0, 2]]
TXOR = [[Q, Q, Q, Q]] * 3
SC_XOR3 = PAIRS + [[0, 1, 2]]
TXOR3 = TXOR + [[F(1, 8)] * 8]
TSPECKER = [[H, F(0), F(0), H], [H, F(0), F(0), H], [F(0), H, H, F(0)]]
SC_PATH = [[0, 1], [1, 2]]
TDISAGREE = [[Q, Q, Q, Q], [F(1, 8), F(3, 8), F(1, 8), F(3, 8)]]

FRE = ("two-way bounds max(0, a + b - 1) <= P(A and B) <= min(a, b) after M. Frechet, Sur les tableaux de "
       "correlation dont les marges sont donnees, Ann. Univ. Lyon, 3e serie, sect. A, 14 (1951) 53-77, and "
       "W. Hoeffding (1940)")
HAIL = ("bounds on events as linear programs after T. Hailperin, Best possible inequalities for the probability "
        "of a logical function of events, Amer. Math. Monthly 72(4) (1965) 343-359")
VOR = ("no joint for a cyclic cover after N. N. Vorob'ev, Consistent families of measures and their extensions, "
       "Theory Probab. Appl. 7 (1962) 147-163, and E. Specker (1960)")
SCOPE = ("states what the given tables allow, nothing about whether they are right; not a causal claim and not a "
         "copula; sharp relative to the stated tables only; discrete variables only")
BIN2 = "two binary events; tables P(A) and P(B); target P(A and B) unless stated"
XOR_A = "three binary variables, each fair, every pair independent (pairwise tables only)"

Fixture = tuple[str, str, tuple[object, ...], dict[str, str]]

FIXTURES: list[Fixture] = [
    ("sixty_forty_upper", "Q.marg_upper", (AR2, SC2, T64, BOTH2), {
        "source": "constructed; " + FRE, "citation_status": "unvalidated", "assumptions": BIN2,
        "claim": "P(A) = 3/5 and P(B) = 2/5 allow at most 2/5 for P(A and B), attained (B inside A)",
        "scope": SCOPE, "expected": "ACCEPT", "expected_value": "2/5"}),
    ("sixty_forty_lower", "Q.marg_lower", (AR2, SC2, T64, BOTH2), {
        "source": "constructed; " + FRE, "citation_status": "unvalidated", "assumptions": BIN2,
        "claim": "P(A) = 3/5 and P(B) = 2/5 allow 0 for P(A and B), attained (A and B disjoint)",
        "scope": SCOPE, "expected": "ACCEPT", "expected_value": "0"}),
    ("sixty_forty_abstain", "Q.marg_verdict", (AR2, SC2, T64, BOTH2, F(1, 10)), {
        "source": "constructed; " + FRE, "citation_status": "unvalidated", "assumptions": BIN2,
        "claim": "against tau = 1/10, P(A and B) in [0, 2/5] straddles the threshold: abstain",
        "scope": SCOPE, "expected": "ACCEPT", "expected_verdict": "abstain"}),
    ("sixty_forty_reject", "Q.marg_verdict", (AR2, SC2, T64, BOTH2, H), {
        "source": "constructed; " + FRE, "citation_status": "unvalidated", "assumptions": BIN2,
        "claim": "against tau = 1/2, every joint law has P(A and B) <= 2/5 < 1/2: reject",
        "scope": SCOPE, "expected": "ACCEPT", "expected_verdict": "reject"}),
    ("sixty_forty_tie", "Q.marg_verdict", (AR2, SC2, T64, BOTH2, F(0)), {
        "source": "constructed", "citation_status": "constructed", "assumptions": BIN2,
        "claim": "tau = 0 equals the lower bound L = 0: abstain (equality abstains)",
        "scope": SCOPE + "; equality at the threshold abstains", "expected": "ACCEPT",
        "expected_verdict": "abstain"}),
    ("sixty_forty_either_accept", "Q.marg_verdict", (AR2, SC2, T64, EITHER2, H), {
        "source": "constructed; " + HAIL, "citation_status": "unvalidated",
        "assumptions": "two binary events; tables P(A) and P(B); target P(A or B)",
        "claim": "every joint law has P(A or B) >= 3/5 > 1/2: accept",
        "scope": SCOPE, "expected": "ACCEPT", "expected_verdict": "accept"}),
    ("three_margins_upper", "Q.marg_upper", (AR3, SC3, T3, ALL3), {
        "source": "constructed; " + HAIL, "citation_status": "unvalidated",
        "assumptions": "three binary events with margins 3/5, 2/5, 7/10; target P(A and B and C)",
        "claim": "P(A and B and C) is at most 2/5, attained", "scope": SCOPE, "expected": "ACCEPT",
        "expected_value": "2/5"}),
    ("three_margins_lower", "Q.marg_lower", (AR3, SC3, T3, ALL3), {
        "source": "constructed; " + HAIL, "citation_status": "unvalidated",
        "assumptions": "three binary events with margins 3/5, 2/5, 7/10; target P(A and B and C)",
        "claim": "P(A and B and C) can be 0 (3/5 + 2/5 + 7/10 - 2 < 0), attained", "scope": SCOPE,
        "expected": "ACCEPT", "expected_value": "0"}),
    ("xor_nonidentified", "Q.marg_nonidentified", (AR3, PAIRS, TXOR, ALL3), {
        "source": "constructed", "citation_status": "constructed", "assumptions": XOR_A,
        "claim": "two joint laws match every pairwise table (even and odd parity) with P(X = Y = Z = 1) = 0 "
                 "and 1/4: no pairwise statistic identifies the three-way quantity",
        "scope": SCOPE, "expected": "ACCEPT"}),
    ("xor_upper", "Q.marg_upper", (AR3, PAIRS, TXOR, ALL3), {
        "source": "constructed", "citation_status": "constructed", "assumptions": XOR_A,
        "claim": "P(X = Y = Z = 1) is at most 1/4 (odd parity attains it)", "scope": SCOPE,
        "expected": "ACCEPT", "expected_value": "1/4"}),
    ("xor_lower", "Q.marg_lower", (AR3, PAIRS, TXOR, ALL3), {
        "source": "constructed", "citation_status": "constructed", "assumptions": XOR_A,
        "claim": "P(X = Y = Z = 1) can be 0 (Z = X xor Y attains it)", "scope": SCOPE,
        "expected": "ACCEPT", "expected_value": "0"}),
    ("xor_threeway_point", "Q.marg_verdict", (AR3, SC_XOR3, TXOR3, ALL3, F(1, 10)), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": XOR_A + ", plus the three-way table (independence)",
        "claim": "control: with the three-way table the range collapses to the point 1/8 > 1/10: accept",
        "scope": SCOPE + "; adding a table can only narrow the range", "expected": "ACCEPT",
        "expected_verdict": "accept"}),
    ("specker_no_joint", "Q.marg_no_joint", (AR3, PAIRS, TSPECKER), {
        "source": "constructed; " + VOR, "citation_status": "unvalidated",
        "assumptions": "pairwise tables on the cyclic cover XY, YZ, XZ: X = Y, Y = Z, X != Z with certainty",
        "claim": "no joint distribution of X, Y, Z has these pairwise tables", "scope": SCOPE,
        "expected": "ACCEPT"}),
    ("disagree_no_joint", "Q.marg_no_joint", (AR3, SC_PATH, TDISAGREE), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "tables XY (P(Y = 1) = 1/2) and YZ (P(Y = 1) = 3/4) disagree on Y",
        "claim": "no joint distribution has both tables", "scope": SCOPE, "expected": "ACCEPT"}),
]


def toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render(name: str, spec_id: str, args: tuple[object, ...], meta: dict[str, str]) -> tuple[str, str]:
    cert = specs.produce(spec_id, *args)
    data = cert["data"]
    got = {"verdict": data.get("verdict"), "value": data.get("u", data.get("l"))}
    for key in ("verdict", "value"):
        want = meta.get(f"expected_{key}")
        if want is not None and str(got[key]) != want:
            raise SystemExit(f"{name}: the producer found {key} {got[key]}, the fixture expects {want}: "
                             f"record this as a finding, do not overwrite it")
    js = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
    tm = f"# provenance for {name}.json (not part of the hashed certificate)\nspec_id = {toml_str(spec_id)}\n"
    tm += "".join(f"{k} = {toml_str(v)}\n" for k, v in meta.items())
    return js, tm


def main(argv: list[str]) -> int:
    check = "--check" in argv
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, spec_id, args, meta in FIXTURES:
        js, tm = render(name, spec_id, args, meta)
        for path, text in ((OUT / f"{name}.json", js), (OUT / f"{name}.meta.toml", tm)):
            if check:
                if not path.is_file() or path.read_text(encoding="utf-8") != text:
                    print(f"STALE {path.name}")
                    bad += 1
            else:
                path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(FIXTURES)} fixtures {'checked' if check else 'written'} in {OUT}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
