#!/usr/bin/env python3
"""Write the F1 linear-programming corpus: python/corpus/lp/<name>.json (the certificate, produced by the
untrusted exact simplex in custodes_cert.lp) and <name>.meta.toml (provenance, outside the hashed
certificate).

    python python/gen_lp_corpus.py [--check]

--check regenerates in memory and fails if any file on disk differs. Publication is provenance, not proof:
every fixture here is checked like any other certificate, and `expected_value` records what the source
states so that a disagreement is visible rather than silently overwritten.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import specs  # noqa: E402

OUT = Path(__file__).resolve().parent / "corpus" / "lp"

Fixture = tuple[str, str, list[list[F]], list[F], list[F], dict[str, str]]


def q(*v: object) -> list[F]:
    return [F(str(x)) for x in v]


FIXTURES: list[Fixture] = [
    ("textbook_2x2", "Q.lp_optimal", [q(1, 2), q(3, 1)], q(4, 6), q(1, 1), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "none beyond the program as stated",
        "claim": "max x1 + x2 subject to x1 + 2 x2 <= 4, 3 x1 + x2 <= 6, x >= 0 is 14/5",
        "scope": "the optimal value; the optimal point is one witness, not claimed unique",
        "expected": "ACCEPT", "expected_value": "14/5"}),
    ("klee_minty_3", "Q.lp_optimal", [q(1, 0, 0), q(20, 1, 0), q(200, 20, 1)], q(1, 100, 10000), q(100, 10, 1), {
        "source": "V. Klee and G. J. Minty, How good is the simplex algorithm?, in O. Shisha (ed.), "
                  "Inequalities III, Academic Press, 1972, 159-175; this scaling as in V. Chvatal, "
                  "Linear Programming, W. H. Freeman, 1983",
        "citation_status": "inherited",
        "assumptions": "none beyond the program as stated",
        "claim": "the 3-dimensional Klee-Minty cube has optimum 10000, at x = (0, 0, 10000)",
        "scope": "the optimal value only; says nothing about how many pivots any algorithm needs",
        "expected": "ACCEPT", "expected_value": "10000"}),
    ("beale_cycling", "Q.lp_optimal",
     [q("1/4", -60, "-1/25", 9), q("1/2", -90, "-1/50", 3), q(0, 0, 1, 0)], q(0, 0, 1), q("3/4", -150, "1/50", -6), {
        "source": "E. M. L. Beale, Cycling in the dual simplex algorithm, Naval Research Logistics "
                  "Quarterly 2 (1955), 269-275",
        "citation_status": "inherited",
        "assumptions": "none beyond the program as stated",
        "claim": "Beale's degenerate program, on which the simplex method cycles without an anti-cycling "
                 "rule, has optimum 1/20",
        "scope": "the optimal value; the certificate does not depend on the pivot rule that found it",
        "expected": "ACCEPT", "expected_value": "1/20"}),
    ("multiple_optima", "Q.lp_optimal", [q(1, 1)], q(1), q(1, 1), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "none",
        "claim": "max x1 + x2 subject to x1 + x2 <= 1, x >= 0 is 1 (a whole edge is optimal)",
        "scope": "the value; the witness is one of infinitely many optimal points",
        "expected": "ACCEPT", "expected_value": "1"}),
    ("zero_objective", "Q.lp_optimal", [q(1, -1)], q(2), q(0, 0), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "none",
        "claim": "a feasible program with objective 0 has optimum 0",
        "scope": "boundary case: every feasible point is optimal",
        "expected": "ACCEPT", "expected_value": "0"}),
    ("farkas_two_rows", "Q.lp_infeasible", [q(1, -1), q(-1, 1)], q(-2, 1), q(0, 0), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "none",
        "claim": "no x >= 0 has x1 - x2 <= -2 and -x1 + x2 <= 1 (adding them gives 0 <= -1)",
        "scope": "impossibility of the constraint set; no objective is involved",
        "expected": "ACCEPT"}),
    ("unbounded_ray", "Q.lp_unbounded", [q(1, -1), q(1, -2)], q(1, 0), q(1, 1), {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "none",
        "claim": "x1 + x2 is unbounded above on x1 - x2 <= 1, x1 - 2 x2 <= 0, x >= 0",
        "scope": "unboundedness of this objective; the feasible set is nonempty",
        "expected": "ACCEPT"}),
]


def toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render(name: str, spec_id: str, A: list[list[F]], b: list[F], c: list[F], meta: dict[str, str]) -> tuple[str, str]:
    cert = specs.produce(spec_id, A, b) if spec_id == "Q.lp_infeasible" else specs.produce(spec_id, A, b, c)
    if "expected_value" in meta and cert["data"].get("v") != meta["expected_value"]:
        raise SystemExit(f"{name}: the producer found {cert['data'].get('v')}, the source states "
                         f"{meta['expected_value']}: record this as a finding, do not overwrite it")
    js = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
    tm = f"# provenance for {name}.json (not part of the hashed certificate)\nspec_id = {toml_str(spec_id)}\n"
    tm += "".join(f"{k} = {toml_str(v)}\n" for k, v in meta.items())
    return js, tm


def main(argv: list[str]) -> int:
    check = "--check" in argv
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, spec_id, A, b, c, meta in FIXTURES:
        js, tm = render(name, spec_id, A, b, c, meta)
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
