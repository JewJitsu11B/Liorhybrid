#!/usr/bin/env python3
"""Write the corpus of exposure effects and published claims, python/corpus/exposure: ten F4 certificates <name>.json, made by
the untrusted producers in custodes_cert.moderation, each with a sidecar <name>.meta.toml.

    python python/gen_exposure_corpus.py [--check]

--check regenerates in memory and prints STALE <file> for every file that differs, is missing or is not made here.

Exposure: the points 0 to 4 are numbers of exposures, and the rule is that a judgment changes by at most one point per
further exposure. The exposed group is observed at 0 and 4 exposures, the control group at 1 and 3; the question is about 2.

Published claims: point 0 is the setting that was reported, point 1 another one, and the reported effect is the unit, so that
no number of a publication is needed. A claim that states no rule for other settings gets the distance infinity between them.
One constructed entry shows what a claim would have to add.

Bands and verdicts are stated by hand in FIXTURES; a producer that finds another value stops the run, so that a disagreement
is seen and not overwritten."""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import specs  # noqa: E402

OUT = Path(__file__).resolve().parent / "corpus" / "exposure"

Value = str | list[str]
Seen = dict[int, int]            # point -> the value observed there


class Setting(NamedTuple):
    """What the points are, the rule in words, and its limit between two points: `step` for each step, `flat` between any
    two different points, neither when no rule is stated."""
    points: list[str]
    rule: str
    step: F | None = None
    flat: F | None = None

    def distance(self) -> list[list[F | None]]:
        n = len(self.points)
        return [[F(0) if u == v else self.flat if self.step is None else self.step * abs(u - v) for v in range(n)] for u in range(n)]

    def limit(self) -> str:
        return f"{self.step} per step" if self.step is not None else "none" if self.flat is None else str(self.flat)


NUMBERS = ["0: no exposure", "1: one exposure", "2: two exposures", "3: three exposures", "4: four exposures"]
SETTINGS = ["0: the setting that was reported", "1: another setting"]
EXPOSURES = Setting(NUMBERS, "the judgment changes by at most 1 point per further exposure", step=F(1))
NO_RULE = Setting(SETTINGS, "none stated")
QUARTER = Setting(SETTINGS, "the value of each group changes by at most 1/4 between the two settings, in units of the reported effect", flat=F(1, 4))

EXPOSED, CONTROL = {0: 3, 4: 5}, {1: 1, 3: 1}
TREATED, UNTREATED = {0: 1}, {0: 0}

# The first sentence of every `scope`: step 13a looks for it, character by character.
SCOPE = "This is about the stated numbers and the stated rule only: it does not say that the technique works or that it does not work."
CLAIM_SCOPE = "The claim gives a result for its own setting and no rule for others; an abstain is not evidence against it."
ONE = "The observations are constructed; that the rule holds for people is assumed and not shown."
TWO = f"{ONE} Each group is a problem of its own, and nothing is said about what makes them differ."
TIE = "Equality at the threshold abstains."
OPEN = "That neither answer is forced does not mean that there is no effect."
ASSUMPTIONS = "the observed values and the rule as stated; judgments are at least zero and have no upper end"
FORM = "constructed: the form of a published claim, no publication named"
REVIEWS = ["C. F. Sharpley, Predicate matching in NLP: A review of research on the preferred representational system, Journal of "
           "Counseling Psychology 31(2), 1984, 238-248",
           "T. Witkowski, Thirty-Five Years of Research on Neuro-Linguistic Programming, Polish Psychological Bulletin 41(2), 2010, 58-66"]
ALONE = "Judgments of an exposed group, asked about a number of exposures at which it was not observed."
AGAINST = "Judgments of an exposed group against those of a control group, asked about a number of exposures at which neither was observed."


class Fixture(NamedTuple):
    """One certificate. `bands` are the lower and the upper end for each group, stated by hand."""
    name: str
    setting: Setting
    groups: list[Seen]
    at: int
    tau: F
    bands: list[tuple[str, str]]
    verdict: str
    lead: str
    limit: str


E, C, FREE = ("3", "5"), ("0", "2"), ("0", "inf")
FIXTURES = [
    Fixture("exposed_accept", EXPOSURES, [EXPOSED], 2, F(2), [E], "accept", ALONE, ONE),
    Fixture("exposed_abstain", EXPOSURES, [EXPOSED], 2, F(4), [E], "abstain", ALONE, f"{ONE} {OPEN}"),
    Fixture("exposed_reject", EXPOSURES, [EXPOSED], 2, F(6), [E], "reject", ALONE, ONE),
    Fixture("contrast_accept", EXPOSURES, [EXPOSED, CONTROL], 2, F(1, 2), [E, C], "accept", AGAINST, TWO),
    Fixture("contrast_tie", EXPOSURES, [EXPOSED, CONTROL], 2, F(1), [E, C], "abstain", AGAINST, f"{TWO} {TIE}"),
    Fixture("contrast_abstain", EXPOSURES, [EXPOSED, CONTROL], 2, F(2), [E, C], "abstain", AGAINST, f"{TWO} {OPEN}"),
    Fixture("contrast_reject", EXPOSURES, [EXPOSED, CONTROL], 2, F(6), [E, C], "reject", AGAINST, TWO),
    Fixture("claim_two_groups_abstain", NO_RULE, [TREATED, UNTREATED], 1, F(0), [FREE, FREE], "abstain",
            "A claim of the published form: a group with a technique showed an effect, a group without it showed none, and the effect is "
            "the unit. The question is whether there is any lead at all in another setting; in the reported setting the same data force one.",
            f"{CLAIM_SCOPE} The certificate is about this one threshold."),
    Fixture("claim_one_group_abstain", NO_RULE, [TREATED], 1, F(0), [FREE], "abstain",
            "A claim of the published form: a technique had an effect in one group, and the effect is the unit. The question is whether "
            "there is any effect at all in another setting; in the reported setting the same data force one.",
            f"{CLAIM_SCOPE} The certificate is about this one threshold."),
    Fixture("claim_with_rule_accept", QUARTER, [TREATED, UNTREATED], 1, F(0), [("3/4", "5/4"), ("0", "1/4")], "accept",
            "Two groups as in a published claim, with a constructed limit for the change between the settings. The question is whether "
            "there is any lead at all in the other setting.",
            "The limit is constructed and no publication states it; a limit of half the effect would leave the question open."),
]


def result(fx: Fixture) -> str:
    """The last sentence of the claim, which holds all its numbers."""
    spans = [f"{lo} to {'infinity' if up == 'inf' else up}" for lo, up in fx.bands]
    where = spans[0] if len(spans) == 1 else f"{spans[0]} for the first group and in {spans[1]} for the second"
    what = "a value" if len(spans) == 1 else "a lead of the first over the second"
    says = {"accept": f"{what} of more than {fx.tau} is forced", "reject": f"{what} of less than {fx.tau} is forced",
            "abstain": f"neither {what} of more than {fx.tau} nor one of less than {fx.tau} is forced"}
    return f"At point {fx.at} every judgment that fits lies in {where}: {says[fx.verdict]}."


def toml_value(v: Value) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(map(toml_value, v)) + "]"
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def sidecar(fx: Fixture, spec_id: str) -> str:
    seen = [[f"{p}: {v}" for p, v in g.items()] for g in fx.groups]
    claim = fx.setting is NO_RULE
    meta: dict[str, Value] = {
        "spec_id": spec_id, "source": FORM if claim else "constructed", "citation_status": "unvalidated" if claim else "constructed",
        "assumptions": ASSUMPTIONS, "claim": f"{fx.lead} {result(fx)}", "scope": f"{SCOPE} {fx.limit}", "expected": "ACCEPT",
        "expected_verdict": fx.verdict, "points": fx.setting.points, "rule": fx.setting.rule, "rule_limit": fx.setting.limit(),
        **dict(zip(("first", "second"), seen)), "asked_at": str(fx.at), "tau": str(fx.tau)}
    if claim:
        meta |= {"unit": "the reported effect", "context": REVIEWS}
    head = f"# provenance for {fx.name}.json (not part of the hashed certificate)\n"
    return head + "".join(f"{k} = {toml_value(v)}\n" for k, v in meta.items())


def render() -> dict[str, str]:
    """Every file of the corpus, name to text."""
    out: dict[str, str] = {}
    for fx in FIXTURES:
        groups = [(fx.setting.distance(), list(g), [F(v) for v in g.values()]) for g in fx.groups]
        one = len(groups) == 1
        spec_id = "Q.mod_conditional" if one else "Q.mod_contrast"
        cert = specs.produce(spec_id, *(groups[0] if one else groups), fx.at, fx.tau)
        data = cert["data"]
        found = [(data["L"], data["U"])] if one else [(data["L1"], data["U1"]), (data["L2"], data["U2"])]
        if (found, data["verdict"]) != (fx.bands, fx.verdict):
            raise SystemExit(f"{fx.name}: found {found} and {data['verdict']}, stated {fx.bands} and {fx.verdict}: record this as a "
                             "finding, do not overwrite it")
        out[f"{fx.name}.json"] = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
        out[f"{fx.name}.meta.toml"] = sidecar(fx, spec_id)
    return out


def main(argv: list[str]) -> int:
    files = render()
    stale: list[str] = []
    if "--check" in argv:
        on_disk = {p.name: p.read_bytes() for p in OUT.iterdir()} if OUT.is_dir() else {}
        stale = sorted(name for name in {*files, *on_disk} if name not in files or on_disk.get(name) != files[name].encode())
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (OUT / name).write_text(text, encoding="utf-8", newline="\n")
    print("".join(f"STALE {name}\n" for name in stale) + f"{len(FIXTURES)} fixtures {'checked' if '--check' in argv else 'written'} in {OUT}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
