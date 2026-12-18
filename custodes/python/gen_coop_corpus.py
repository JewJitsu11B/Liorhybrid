#!/usr/bin/env python3
"""Write the coalition corpus (TU games, the core; on F1) and its planted faults.

    python/corpus/coop/<name>.json       the certificate, produced by the untrusted custodes_cert.coop
    python/corpus/coop/<name>.meta.toml  provenance, outside the hashed certificate (v0.1.6 section 1b)
    python/faults/coop/<id>.json         a planted fault: a well-formed, re-hashed certificate for a
                                         corrupted claim or witness
    python/faults/coop/faults.toml       each fault, the layers that must refuse it, and the named reason

    python python/gen_coop_corpus.py [--check]

--check regenerates in memory and fails if any file on disk differs. Publication is provenance, not proof:
every fixture is checked like any other certificate, and `expected_value` records what the source states
so that a disagreement is visible rather than silently overwritten. Every citation is unvalidated
(`inherited`) until the citation-ledger pass of step 18.
"""
from __future__ import annotations

import itertools
import json
import sys
from collections.abc import Callable
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from custodes_cert import schema, specs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "corpus" / "coop"
FAULTS = HERE / "faults" / "coop"


def q(*v: object) -> list[F]:
    return [F(str(x)) for x in v]


def by_mask(n: int, worth: Callable[[list[int]], int | F]) -> list[F]:
    """The table of v by bitmask, from a function of the sorted member list."""
    return [F(worth([i for i in range(n) if m >> i & 1])) for m in range(1 << n)]


def shapley(n: int, v: list[F]) -> list[F]:
    """The Shapley value by averaging marginal contributions over every order of arrival."""
    phi = [F(0)] * n
    orders = list(itertools.permutations(range(n)))
    for order in orders:
        m = 0
        for i in order:
            phi[i] += v[m | 1 << i] - v[m]
            m |= 1 << i
    return [p / len(orders) for p in phi]


GLOVE = by_mask(3, lambda S: 1 if 0 in S and (1 in S or 2 in S) else 0)
MAJ3 = by_mask(3, lambda S: 1 if len(S) >= 2 else 0)
W = [1, 2, 4]
CONVEX = by_mask(3, lambda S: F(sum(W[i] for i in S) ** 2, 2))
QUORUM4 = by_mask(4, lambda S: 1 if len(S) >= 3 else 0)
GLOVE22 = by_mask(4, lambda S: min(sum(1 for i in S if i < 2), sum(1 for i in S if i >= 2)))

TEXTBOOK = ("M. Maschler, E. Solan and S. Zamir, Game Theory, Cambridge University Press, 2013, "
            "chapter 17 (the core)")
BS = ("O. N. Bondareva, Some applications of linear programming methods to the theory of cooperative games, "
      "Problemy Kibernetiki 10 (1963), 119-139; L. S. Shapley, On balanced sets and cores, Naval Research "
      "Logistics Quarterly 14(4) (1967), 453-460")

# (name, spec_id, n, v, witness or None (the producer finds one), sidecar)
Fixture = tuple[str, str, int, list[F], object, dict[str, str]]

FIXTURES: list[Fixture] = [
    ("glove_one_left_two_right", "Q.coop_core_member", 3, GLOVE, None, {
        "source": TEXTBOOK, "citation_status": "inherited",
        "assumptions": "transferable utility; a left and a right glove make a pair worth 1",
        "claim": "player 0 holds the only left glove, players 1 and 2 a right glove each; the allocation "
                 "(1, 0, 0) is in the core (it is the whole core: the scarce side takes everything)",
        "scope": "the certificate shows (1, 0, 0) is a core point; that it is the only one is the textbook "
                 "statement, not part of the certificate",
        "expected": "ACCEPT", "expected_value": "['1', '0', '0']"}),
    ("glove_two_left_two_right", "Q.coop_core_member", 4, GLOVE22, None, {
        "source": "constructed (the balanced glove market)", "citation_status": "constructed",
        "assumptions": "transferable utility; players 0, 1 hold left gloves, 2, 3 right gloves",
        "claim": "the allocation found by the producer is in the core of the 2 + 2 glove game",
        "scope": "degenerate case: the core is a segment; the witness is one of infinitely many core points",
        "expected": "ACCEPT"}),
    ("convex_shapley_in_core", "Q.coop_core_member", 3, CONVEX, shapley(3, CONVEX), {
        "source": "L. S. Shapley, Cores of convex games, International Journal of Game Theory 1 (1971), 11-26",
        "citation_status": "inherited",
        "assumptions": "v(S) = w(S)^2 / 2 with weights w = (1, 2, 4), a convex (supermodular) game",
        "claim": "the Shapley value (7/2, 7, 14) of this convex game is in its core",
        "scope": "this game and this point; the general theorem (the Shapley value of every convex game is "
                 "in the core) is the cited result, not certified",
        "expected": "ACCEPT", "expected_value": "['7/2', '7', '14']"}),
    ("one_player_zero", "Q.coop_core_member", 1, q(0, 0), None, {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "none",
        "claim": "the one-player game with v = 0 has the core point x = (0)",
        "scope": "boundary case: one player, zero worth",
        "expected": "ACCEPT", "expected_value": "['0']"}),
    ("one_player_positive", "Q.coop_core_member", 1, q(0, "5/2"), None, {
        "source": "constructed", "citation_status": "constructed",
        "assumptions": "none",
        "claim": "the one-player game with v({0}) = 5/2 has the core point x = (5/2)",
        "scope": "boundary case: one player",
        "expected": "ACCEPT", "expected_value": "['5/2']"}),
    ("majority_three_empty", "Q.coop_core_empty", 3, MAJ3, None, {
        "source": "J. von Neumann and O. Morgenstern, Theory of Games and Economic Behavior, Princeton "
                  "University Press, 1944 (the three-person majority game); theorem: " + BS,
        "citation_status": "inherited",
        "assumptions": "transferable utility; any two of three players win 1",
        "claim": "the core of the three-player majority game is empty: weights 1/2 on each pair balance and "
                 "give 3/2 > 1",
        "scope": "emptiness of the core only; says nothing about other solution concepts (nucleolus, "
                 "Shapley value, stable sets)",
        "expected": "ACCEPT", "expected_value": "[[3, '1/2'], [5, '1/2'], [6, '1/2']]"}),
    ("quorum_three_of_four_empty", "Q.coop_core_empty", 4, QUORUM4, None, {
        "source": "constructed; theorem: " + BS, "citation_status": "constructed",
        "assumptions": "transferable utility; any three of four players win 1",
        "claim": "the core of the three-of-four quorum game is empty",
        "scope": "emptiness of the core only; the witness is one balanced family with a strict gap",
        "expected": "ACCEPT"}),
]


def toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def produce(spec_id: str, n: int, v: list[F], w: object) -> schema.Cert:
    return specs.produce(spec_id, n, v) if w is None else specs.produce(spec_id, n, v, w)


def render(name: str, spec_id: str, n: int, v: list[F], w: object, meta: dict[str, str]) -> tuple[str, str]:
    cert = produce(spec_id, n, v, w)
    key = "x" if spec_id == "Q.coop_core_member" else "lambda"
    got = str(cert["data"][key])
    if "expected_value" in meta and got != meta["expected_value"]:
        raise SystemExit(f"{name}: the producer found {got}, the source states {meta['expected_value']}: "
                         "record this as a finding, do not overwrite it")
    js = json.dumps(cert, indent=1, ensure_ascii=False) + "\n"
    tm = f"# provenance for {name}.json (not part of the hashed certificate)\nspec_id = {toml_str(spec_id)}\n"
    tm += "".join(f"{k} = {toml_str(val)}\n" for k, val in meta.items())
    return js, tm


# ---------------------------------------------------------------- planted faults
# (id, spec_id, data, refused_by, reasons per layer, why). Layers: "schema" (the Python decoder, and the Rust
# schema arm once integrated), "kernel" (decide +kernel on the emitted Lean file: REJECT), "recheck"
# (python/check_core.py: a FAIL line containing the reason). Every certificate is re-hashed, so the
# corruption is what is caught, never the stale sha256.
Fault = tuple[str, str, dict[str, object], list[str], dict[str, str], str]


def enc(v: list[F]) -> list[str]:
    return [schema.enc_q(t) for t in v]


def faults() -> list[Fault]:
    sh = shapley(3, CONVEX)
    over = [sh[0] + F(1, 2)] + sh[1:]
    return [
        ("coop_cover_twice", "Q.coop_core_empty",
         {"n": 3, "v": enc(MAJ3), "lambda": [[3, "1"], [5, "1/2"], [6, "1/2"]]},
         ["kernel", "recheck"], {"recheck": "every player's coalitions weigh 1"},
         "weights cover players 0 and 1 with total 3/2: not balanced"),
        ("coop_negative_weight", "Q.coop_core_empty",
         {"n": 3, "v": enc(MAJ3), "lambda": [[1, "-1"], [3, "1"], [5, "1"]]},
         ["kernel", "recheck"], {"recheck": "lambda weights >= 0"},
         "a weight of -1 on {0}; coverage is 1 for every player and the gap is 2 > 1, so only the sign is wrong "
         "(the Rust arm is shape-only and accepts it: a weight's sign is a value, left to the kernel)"),
        ("coop_tie_no_gap", "Q.coop_core_empty",
         {"n": 3, "v": enc(GLOVE), "lambda": [[3, "1"], [4, "1"]]},
         ["kernel", "recheck"], {"recheck": "strict gap"},
         "glove game, weights 1 on {0,1} and {2}: balanced, but sum lam v = 1 = v(N) exactly; the tie is refused "
         "(and the glove core is in fact nonempty)"),
        ("coop_tie_true_claim", "Q.coop_core_empty",
         {"n": 3, "v": enc(MAJ3), "lambda": [[7, "1"]]},
         ["kernel", "recheck"], {"recheck": "strict gap"},
         "majority game (whose core IS empty), weight 1 on the grand coalition: balanced, sum lam v = 1 = v(N); "
         "a true claim with a tie witness, so only the strict-gap check can refuse it"),
        ("coop_alloc_over", "Q.coop_core_member",
         {"n": 3, "v": enc(CONVEX), "x": enc(over)},
         ["kernel", "recheck"], {"recheck": "efficiency"},
         "the Shapley value with 1/2 (one unit of the denominator) added to player 0: sums to v(N) + 1/2"),
        ("coop_alloc_blocked", "Q.coop_core_member",
         {"n": 3, "v": enc(GLOVE), "x": ["0", "1", "0"]},
         ["kernel", "recheck"], {"recheck": "no coalition blocks x"},
         "glove game, x = (0, 1, 0): efficient, but coalition {0, 2} (mask 5) gets 0 < 1, short by one unit"),
        ("coop_member_of_empty_core", "Q.coop_core_member",
         {"n": 3, "v": enc(MAJ3), "x": ["1/3", "1/3", "1/3"]},
         ["kernel", "recheck"], {"recheck": "the core is nonempty"},
         "majority game, equal split: every pair gets 2/3 < 1; the claim is false, decided without the witness"),
        ("coop_v_empty_nonzero", "Q.coop_core_empty",
         {"n": 3, "v": ["1"] + enc(MAJ3)[1:], "lambda": [[3, "1/2"], [5, "1/2"], [6, "1/2"]]},
         ["kernel", "recheck"], {"recheck": "v(empty coalition) = 0"},
         "v(empty) = 1: not a TU game; refused by the kernel's v(empty) = 0 check, not by the decoder, so a "
         "corrupted value reaches the kernel"),
        ("coop_mask_out_of_range", "Q.coop_core_empty",
         {"n": 3, "v": enc(MAJ3), "lambda": [[3, "1/2"], [5, "1/2"], [6, "1/2"], [8, "1"]]},
         ["schema", "recheck"], {"schema": "lambda[3] mask must be an integer in [1, 8)",
                                 "recheck": "lambda masks are integers in [1, 2^n)"},
         "mask 8 names no coalition of 3 players; lamOfList would silently ignore it, so the decoder must refuse"),
        ("coop_mask_zero", "Q.coop_core_empty",
         {"n": 3, "v": enc(MAJ3), "lambda": [[0, "1"], [3, "1/2"], [5, "1/2"], [6, "1/2"]]},
         ["schema", "recheck"], {"schema": "lambda[0] mask must be an integer in [1, 8)",
                                 "recheck": "lambda masks are integers in [1, 2^n)"},
         "mask 0 is the empty coalition, which no player is in: a weight there is meaningless"),
        ("coop_mask_repeated", "Q.coop_core_empty",
         {"n": 3, "v": enc(MAJ3), "lambda": [[3, "1/2"], [3, "1"], [5, "1/2"], [6, "1/2"]]},
         ["schema", "recheck"], {"schema": "lambda: mask 3 appears twice", "recheck": "lambda masks are distinct"},
         "mask 3 twice; lamOfList reads the first entry only, so the second would be silently shadowed"),
        ("coop_v_short", "Q.coop_core_member",
         {"n": 3, "v": enc(GLOVE)[:7], "x": ["1", "0", "0"]},
         ["schema", "recheck"], {"schema": "v must list 2^n = 8 values", "recheck": "v has 2^n = 8 entries"},
         "v has 7 entries for 3 players"),
        ("coop_n_too_large", "Q.coop_core_member",
         {"n": 9, "v": ["0"] * 512, "x": ["0"] * 9},
         ["schema", "recheck"], {"schema": "n must be an integer in [1, 9)", "recheck": "n is an integer in [1, 8]"},
         "nine players: above the limit of eight"),
    ]


def fault_files() -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    idx = ("# Planted faults for the coalition certificates (python/gen_coop_corpus.py writes this file).\n"
           "# refused_by: the layers that must refuse the fault; reason_<layer>: a substring of that layer's\n"
           "# message (schema: the SchemaError text; recheck: a FAIL line of python/check_core.py; the kernel\n"
           "# verdict is REJECT). tools/coop_faults.py runs every layer.\n")
    for fid, spec_id, data, layers, reasons, why in faults():
        cert = schema.make(spec_id, "Q", dict(data))
        out.append((FAULTS / f"{fid}.json", json.dumps(cert, indent=1, ensure_ascii=False) + "\n"))
        idx += f"\n[[fault]]\nid = {toml_str(fid)}\nfile = {toml_str(fid + '.json')}\nspec_id = {toml_str(spec_id)}\n"
        idx += "refused_by = [" + ", ".join(toml_str(x) for x in layers) + "]\n"
        idx += "".join(f"reason_{k} = {toml_str(r)}\n" for k, r in sorted(reasons.items()))
        idx += f"why = {toml_str(why)}\n"
    out.append((FAULTS / "faults.toml", idx))
    return out


def main(argv: list[str]) -> int:
    check = "--check" in argv
    files: list[tuple[Path, str]] = []
    for name, spec_id, n, v, w, meta in FIXTURES:
        js, tm = render(name, spec_id, n, v, w, meta)
        files += [(OUT / f"{name}.json", js), (OUT / f"{name}.meta.toml", tm)]
    files += fault_files()
    bad = 0
    for path, text in files:
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                print(f"STALE {path.name}")
                bad += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(FIXTURES)} fixtures and {len(files) - 2 * len(FIXTURES) - 1} faults "
          f"{'checked' if check else 'written'} in {OUT} and {FAULTS}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
