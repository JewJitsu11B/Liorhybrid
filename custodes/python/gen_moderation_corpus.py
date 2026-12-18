#!/usr/bin/env python3
"""Write the F4 moderation corpus: python/corpus/moderation/<name>.json (the certificate, produced by the
untrusted producers in custodes_cert.moderation through custodes_cert.specs_moderation) and
<name>.meta.toml (provenance, outside the hashed certificate).

    python python/gen_moderation_corpus.py [--check]

--check regenerates in memory and fails if any file on disk differs. Every fixture states the verdict it
expects (`expected_verdict`); a producer that finds another verdict stops the run, so a disagreement is seen
rather than overwritten.

Two settings, both on exposure (dose) levels 0 .. 4:

* Lipschitz dose response: d(u, v) = |u - v|, so the response moves by at most one unit per dose level.
  Stratum 1 (moderator present) is observed at doses 0 and 4 with responses 2 and 6; stratum 2 (moderator
  absent) with responses 1 and 2. At dose 2 the bands are [4, 4] and [0, 3].
* Monotone dose response: d(u, v) = 0 if u >= v, else infinity, so the only constraint is that the response
  does not decrease with the dose (an asymmetric Lawvere metric with infinite distances). Stratum A is
  observed at doses 1 and 3 with responses 2 and 5, stratum B with responses 0 and 1.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import specs  # noqa: E402

OUT = Path(__file__).resolve().parent / "corpus" / "moderation"

Ext = F | None
N = 5
LIP: list[list[Ext]] = [[F(abs(u - v)) for v in range(N)] for u in range(N)]
MONO: list[list[Ext]] = [[F(0) if u >= v else None for v in range(N)] for u in range(N)]
S1 = (LIP, [0, 4], [F(2), F(6)])
S2 = (LIP, [0, 4], [F(1), F(2)])
SA = (MONO, [1, 3], [F(2), F(5)])
SB = (MONO, [1, 3], [F(0), F(1)])

BK = ("moderator notion after R. M. Baron and D. A. Kenny, The moderator-mediator variable distinction in "
      "social psychological research, J. Pers. Soc. Psychol. 51(6) (1986) 1173-1182")
VW = ("interaction versus effect modification after T. J. VanderWeele, On the distinction between interaction "
      "and effect modification, Epidemiology 20(6) (2009) 863-871")
MAN = "bounds without point identification after C. F. Manski, Nonparametric bounds on treatment effects, Am. Econ. Rev. 80(2) (1990) 319-323"
LIP_A = "response 1-Lipschitz in the dose (d(u, v) = |u - v|); the two strata are independent extension problems"
MONO_A = "response nondecreasing in the dose (d(u, v) = 0 if u >= v, else infinity); strata independent"
SCOPE_C = ("bounds effect differences under the stated data only; not a causal claim about the moderator; the "
           "joint band is the product of the two bands, sharp only under their independence")
SCOPE_1 = "one stratum; bounds the response at the stated dose under the stated data only"

Fixture = tuple[str, str, tuple[object, ...], dict[str, str]]

FIXTURES: list[Fixture] = [
    ("dose_contrast_accept", "Q.mod_contrast", (S1, S2, 2, F(1, 2)), {
        "source": "constructed; " + BK, "citation_status": "unvalidated", "assumptions": LIP_A,
        "claim": "at dose 2 the response with the moderator exceeds the response without it by more than 1/2 "
                 "(bands [4, 4] and [0, 3]: 3 + 1/2 < 4)",
        "scope": SCOPE_C, "expected": "ACCEPT", "expected_verdict": "accept"}),
    ("dose_contrast_tie", "Q.mod_contrast", (S1, S2, 2, F(1)), {
        "source": "constructed; " + VW, "citation_status": "unvalidated", "assumptions": LIP_A,
        "claim": "with tau = 1 the bound sits exactly at the threshold (3 + 1 = 4): the contrast abstains",
        "scope": SCOPE_C + "; equality at the threshold abstains", "expected": "ACCEPT",
        "expected_verdict": "abstain"}),
    ("dose_contrast_straddle", "Q.mod_contrast", (S1, S2, 2, F(2)), {
        "source": "constructed; " + VW, "citation_status": "unvalidated", "assumptions": LIP_A,
        "claim": "with tau = 2 some admissible pair exceeds the threshold and some does not: the contrast abstains",
        "scope": SCOPE_C, "expected": "ACCEPT", "expected_verdict": "abstain"}),
    ("dose_contrast_reject", "Q.mod_contrast", (S1, S2, 2, F(5)), {
        "source": "constructed; " + BK, "citation_status": "unvalidated", "assumptions": LIP_A,
        "claim": "the response with the moderator does not exceed the one without it by more than 5 for any "
                 "admissible pair (4 < 0 + 5)",
        "scope": SCOPE_C, "expected": "ACCEPT", "expected_verdict": "reject"}),
    ("dose_cond_accept", "Q.mod_conditional", (*S1, 2, F(7, 2)), {
        "source": "constructed", "citation_status": "constructed", "assumptions": LIP_A,
        "claim": "with the moderator, the response at dose 2 exceeds 7/2 (band [4, 4])",
        "scope": SCOPE_1, "expected": "ACCEPT", "expected_verdict": "accept"}),
    ("dose_cond_reject", "Q.mod_conditional", (*S2, 2, F(7, 2)), {
        "source": "constructed", "citation_status": "constructed", "assumptions": LIP_A,
        "claim": "without the moderator, the response at dose 2 is below 7/2 (band [0, 3])",
        "scope": SCOPE_1, "expected": "ACCEPT", "expected_verdict": "reject"}),
    ("dose_cond_tie", "Q.mod_conditional", (*S2, 2, F(3)), {
        "source": "constructed", "citation_status": "constructed", "assumptions": LIP_A,
        "claim": "without the moderator, tau = 3 equals the upper bound: the conditional verdict abstains",
        "scope": SCOPE_1 + "; equality at the threshold abstains", "expected": "ACCEPT",
        "expected_verdict": "abstain"}),
    ("monotone_cond_unbounded", "Q.mod_conditional", (*SA, 4, F(4)), {
        "source": "constructed; " + MAN, "citation_status": "unvalidated", "assumptions": MONO_A,
        "claim": "at dose 4 the response exceeds 4 (band [5, infinity): no upper bound, still a verdict)",
        "scope": SCOPE_1, "expected": "ACCEPT", "expected_verdict": "accept"}),
    ("monotone_contrast_accept", "Q.mod_contrast", (SA, SB, 2, F(1, 2)), {
        "source": "constructed; " + MAN, "citation_status": "unvalidated", "assumptions": MONO_A,
        "claim": "at dose 2 the response in stratum A exceeds the response in stratum B by more than 1/2 "
                 "(bands [2, 5] and [0, 1]: 1 + 1/2 < 2)",
        "scope": SCOPE_C, "expected": "ACCEPT", "expected_verdict": "accept"}),
]


def toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render(name: str, spec_id: str, args: tuple[object, ...], meta: dict[str, str]) -> tuple[str, str]:
    cert = specs.produce(spec_id, *args)
    if str(cert["data"].get("verdict")) != meta["expected_verdict"]:
        raise SystemExit(f"{name}: the producer found verdict {cert['data'].get('verdict')}, the fixture "
                         f"expects {meta['expected_verdict']}: record this as a finding, do not overwrite it")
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
