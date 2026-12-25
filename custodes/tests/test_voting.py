"""Family F3, collective decision (lean/Custodes/Social/Voting.lean; v0.1.8.1 step 9): producer, specs,
corpus, planted faults, the independent re-check python/check_voting.py and the Z3 family `voting`.

The Lean layer (decide +kernel on every corpus certificate and kernel fault, plus the Lean sabotage) runs in
tools/voting_faults.py --lean; it needs the built Lean library, so it is not part of this file. The Rust arms
are tested by `cargo test -p custodes-cert --test spec_arms` and sabotaged by tools/rust_spec_sabotage.py.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_voting.py -q
"""
from __future__ import annotations

import itertools
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import schema, specs, voting  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies

ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
CORPUS = REPO / "python" / "corpus" / "voting"


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=ENV, cwd=REPO, timeout=600)


def test_corpus_is_current() -> None:
    r = run("python/gen_voting_corpus.py", "--check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_recheck_passes_corpus() -> None:
    r = run("python/check_voting.py")
    assert r.returncode == 0 and r.stdout.strip().endswith("FAIL=0"), r.stdout


def test_faults_and_sabotage_python_and_z3_layers() -> None:
    r = run("tools/voting_faults.py", "--sabotage")
    assert r.returncode == 0 and " FAIL=0" in r.stdout, r.stdout[-2000:]
    assert not list((REPO / "python").rglob(f"*_{SBT}_sabotage_tmp*"))
    assert not list((REPO / "tools").rglob(f"*_{SBT}_sabotage_tmp*"))


def test_recheck_shares_no_code() -> None:
    src = (REPO / "python" / "check_voting.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+(gen_voting_corpus|voting|specs)", src, re.M)
    assert not re.search(r"^\s*(from|import)\s+custodes_cert", src, re.M)


@pytest.mark.parametrize("counts, voters_ok", [
    ([49, 51, 0], True), ([50, 51, 0], False), ([0, 2**63, 0], False), ([0, 0, 2**64], False),
    ([2**63, 2**64, 2**63], False)], ids=["100", "101", "2^63", "2^64", "both"])
def test_recheck_bounds_the_voters_before_it_expands_them(tmp_path: Path, counts: list[int], voters_ok: bool) -> None:
    """The claim is true for all of these counts (1 beats 0 and 2), so only the bound refuses. The program runs under a
    memory limit of 8 GB: without the bound a count of 2^63 fills all the memory there is."""
    p = tmp_path / "many.json"
    p.write_text(json.dumps({"spec_id": "Q.vote_condorcet_winner", "data": {
        "n": 3, "ballots": [[0, 1, 2], [1, 0, 2], [1, 0, 2]], "counts": counts, "x": 1}}), encoding="utf-8")
    r = subprocess.run(["bash", "-c", 'ulimit -v 8000000 && exec "$0" "$@"', sys.executable, "python/check_voting.py",
                        str(p)], capture_output=True, text=True, env=ENV, cwd=REPO, timeout=600)
    want = ((0, "PASS=5 FAIL=0\n") if voters_ok
            else (1, "FAIL many: the profile has at most 100 voters\nPASS=2 FAIL=1\n"))
    assert (r.returncode, r.stdout) == want, r.stderr[-600:]


def _random_profile(rng: random.Random, n: int, voters: int) -> list[list[int]]:
    perms = [list(p) for p in itertools.permutations(range(n))]
    return [rng.choice(perms) for _ in range(voters)]


@pytest.mark.parametrize("n", [2, 3, 4])
def test_condorcet_exactly_one_answer(n: int) -> None:
    """On seeded random profiles exactly one of the two Condorcet producers succeeds."""
    rng = random.Random(20261218 + n)
    for _ in range(120):
        ballots = _random_profile(rng, n, rng.randint(1, 7))
        win = lose = None
        try:
            win = specs.produce("Q.vote_condorcet_winner", n, ballots)
        except schema.SchemaError:
            pass
        try:
            lose = specs.produce("Q.vote_no_condorcet", n, ballots)
        except schema.SchemaError:
            pass
        assert (win is None) != (lose is None), ballots


@pytest.mark.parametrize("n", [3, 4])
def test_manipulation_producers_agree_with_brute_force(n: int) -> None:
    rng = random.Random(77 + n)
    for _ in range(40):
        P = _random_profile(rng, n, rng.randint(2, 5))
        rule = rng.choice(["plurality", "borda", "copeland"])
        t = list(range(n))
        i = rng.randrange(len(P))
        brute = any(voting.gain((rule, 0), t, P, n, i, list(b)) for b in itertools.permutations(range(n)))
        if brute:
            c = specs.produce("Q.vote_manipulable", n, P, None, rule, t, i)
            assert voting.gain((rule, 0), t, P, n, i, c["data"]["misreport"])
            with pytest.raises(schema.SchemaError, match="gains by reporting"):
                specs.produce("Q.vote_not_manipulable", n, P, None, rule, t, i)
        else:
            specs.produce("Q.vote_not_manipulable", n, P, None, rule, t, i)
            with pytest.raises(schema.SchemaError, match="no beneficial misreport"):
                specs.produce("Q.vote_manipulable", n, P, None, rule, t, i)


def test_known_answers() -> None:
    bvc = voting.expand([[0, 1, 2], [1, 2, 0]], [3, 2])
    assert voting.borda(bvc, 3) == [6, 7, 2]
    assert voting.condorcet_winner(bvc, 3) == 0
    assert voting.copeland([[0, 1, 2], [1, 0, 2]], 3) == [1, 1, -2]
    assert voting.plurality(voting.expand([[0, 1, 2], [1, 2, 0], [2, 1, 0]], [4, 3, 2]), 3) == [4, 3, 2]
    bury = [[0, 1, 2], [1, 0, 2], [1, 0, 2]]
    assert voting.outcome(("borda", 0), [0, 1, 2], bury, 3) == 1
    assert voting.manipulation(("borda", 0), [0, 1, 2], bury, 3, 0) == [0, 2, 1]
    assert voting.manipulation(("borda", 0), [0, 1, 2], bury, 3, 1) is None
    assert voting.scores(("dictator", 5), bury, 3) == [0, 0, 0]


def test_producer_refuses_false_witnesses() -> None:
    paradox = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    with pytest.raises(schema.SchemaError, match="no Condorcet winner"):
        specs.produce("Q.vote_condorcet_winner", 3, paradox)
    with pytest.raises(schema.SchemaError, match="d != x"):
        specs.produce("Q.vote_no_condorcet", 3, paradox, None, [(0, 0), (1, 0), (2, 1)])
    with pytest.raises(schema.SchemaError, match="not the plurality winner set"):
        specs.produce("Q.vote_plurality", 3, [[0, 1, 2], [2, 1, 0]], None, [0])
    with pytest.raises(schema.SchemaError, match="permutation"):
        specs.produce("Q.vote_condorcet_winner", 3, [[0, 0, 1]])
    with pytest.raises(schema.SchemaError, match="not a beneficial misreport"):
        specs.produce("Q.vote_manipulable", 3, [[0, 1, 2], [1, 0, 2], [1, 0, 2]], None, "borda", [0, 1, 2], 0,
                      None, [2, 0, 1])


BASE: dict[str, object] = {"n": 3, "ballots": [[0, 1, 2], [1, 0, 2], [1, 0, 2]], "rule": "borda",
                           "tiebreak": [0, 1, 2], "voter": 0, "misreport": [0, 2, 1]}


@pytest.mark.parametrize("bad, reason", [
    ({"n": 0}, "n must be an integer in [1, 6]"),
    ({"n": True}, "n must be an integer"),
    ({"ballots": []}, "ballots must be a list of 1 to 100"),
    ({"ballots": [[0, 1, 3]]}, "ballots[0] entry must be an integer in [0, 2]"),
    ({"ballots": [[0, 1, 2, 0]]}, "ballots[0] must be a list of at most n = 3"),
    ({"ballots": [["0", 1, 2]]}, "ballots[0] entry must be an integer"),
    ({"counts": [1, 1]}, "counts must give one multiplicity per ballot"),
    ({"counts": [50, 50, 1]}, "counts expand to 101 voters"),
    ({"counts": [0, 0, 0]}, "counts expand to 0 voters; at least 1 is needed"),
    ({"rule": "approval"}, "rule must be one of"),
    ({"rule": "dictator"}, "the key dictator must be present exactly when rule is dictator"),
    ({"dictator": 0}, "the key dictator must be present exactly when rule is dictator"),
    ({"rule": "dictator", "dictator": -1}, "dictator must be an integer in [0, 2]"),
    ({"rule": "dictator", "dictator": 3}, "dictator must be an integer in [0, 2]"),
    ({"rule": "dictator", "dictator": 2, "counts": [1, 0, 1]}, "dictator must be an integer in [0, 1]"),
    ({"rule": "dictator", "dictator": 1, "counts": [0, 1, 0]}, "dictator must be an integer in [0, 0]"),
    ({"voter": -1}, "voter must be an integer"),
    ({"voter": 100}, "voter must be an integer in [0, 99]"),
    ({"tiebreak": [0, 1, 5]}, "tiebreak entry must be an integer in [0, 2]"),
    ({"misreport": [0, 2, 1, 0]}, "misreport must be a list of at most n = 3"),
])
def test_decoder_refuses(bad: dict[str, object], reason: str) -> None:
    with pytest.raises(schema.SchemaError, match=re.escape(reason)):
        specs.get("Q.vote_manipulable").render({**BASE, **bad}, None, "auto")


@pytest.mark.parametrize("good", [
    {"counts": [0, 1, 0]}, {"counts": [50, 50, 0]},                               # 1 voter, 100 voters
    {"rule": "dictator", "dictator": 2}, {"rule": "dictator", "dictator": 0, "counts": [0, 1, 0]},
    {"rule": "dictator", "dictator": 3, "counts": [2, 1, 1]}, {"rule": "dictator", "dictator": 99, "counts": [98, 1, 1]},
])
def test_decoder_accepts_every_voter_as_dictator(good: dict[str, object]) -> None:
    """The last voter of a profile may be the dictator, with counts and without, up to 100 voters."""
    specs.get("Q.vote_manipulable").render({**BASE, **good}, None, "auto")


def test_producer_refuses_an_empty_election_and_an_absent_dictator() -> None:
    ballots = [[0, 1, 2], [1, 0, 2], [1, 0, 2]]
    with pytest.raises(schema.SchemaError, match="1 to 100 ballots"):
        specs.produce("Q.vote_no_condorcet", 3, ballots, [0, 0, 0])
    with pytest.raises(schema.SchemaError, match="dictator index out of range"):
        specs.produce("Q.vote_not_manipulable", 3, ballots, None, "dictator", [0, 1, 2], 0, 3)
    assert specs.produce("Q.vote_not_manipulable", 3, ballots, None, "dictator", [0, 1, 2], 0, 2)["data"]["dictator"] == 2


def test_decoder_leaves_values_to_the_kernel() -> None:
    """Non-permutations, a voter beyond the profile, a self-defeater: all decode (the kernel refuses them)."""
    specs.get("Q.vote_manipulable").render({**BASE, "ballots": [[0, 0, 1]], "voter": 7, "misreport": [1, 1]},
                                           None, "auto")
    specs.get("Q.vote_no_condorcet").render({"n": 3, "ballots": [[0, 1, 2]], "defeaters": [[0, 0]]}, None, "auto")


def test_emitted_lean_names_the_proved_claims() -> None:
    want = {
        "condorcet_paradox_no_winner": ("theorem result : Custodes.Social.Voting.NoCondorcetWinner P",
                                        "Custodes.Social.Voting.checkNoCondorcet_sound P w cert"),
        "borda_vs_condorcet_borda": ("theorem result : ∀ a, a ∈ W ↔ Custodes.Social.Voting.IsBordaWinner P a",
                                     "Custodes.Social.Voting.checkBordaScores P sc"),
        "borda_manipulation": ("theorem result : Custodes.Social.Voting.Manipulable r t P i",
                               "def r : Custodes.Social.Voting.Rule := .borda"),
        "dictatorship_not_manipulable": ("theorem result : Custodes.Social.Voting.NotManipulable r t P i",
                                         "Custodes.Social.Voting.dictatorOf P 0 r_ok"),
        "plurality_condorcet_loser": ("def P_t : List (List Nat) := [[0, 1, 2], [1, 2, 0], [2, 1, 0]]\n"
                                      "def P_c : List Nat := [4, 3, 2]\n"
                                      "theorem P_ok : Custodes.Social.Voting.countedOK 3 P_t P_c = true",
                                      "Custodes.Social.Voting.plurality_sound P W cert"),
    }
    for name, (a, b) in want.items():
        c = json.loads((CORPUS / f"{name}.json").read_text(encoding="utf-8"))
        body = specs.get(c["spec_id"]).render(c["data"], None, "auto")
        assert a in body and b in body, body


def test_every_corpus_file_has_a_sidecar_with_scope() -> None:
    for p in sorted(CORPUS.glob("*.json")):
        meta = p.with_name(p.stem + ".meta.toml").read_text(encoding="utf-8")
        for key in ("source", "citation_status", "claim", "scope", "expected"):
            assert f"\n{key} = " in meta, (p.name, key)


def test_rust_spec_table_matches_python() -> None:
    """Every spec the Python registry knows has a Rust arm with the same field, and no other."""
    rs = (REPO / "rust" / "custodes-cert" / "src" / "spec.rs").read_text(encoding="utf-8")
    table = rs[rs.index("pub const SPECS"):rs.index("];", rs.index("pub const SPECS"))]
    rust = dict(re.findall(r'\("([^"]+)", "([^"]+)"\)', table))
    py = {k: s.field for k, s in specs.SPECS.items()}
    assert rust == py
    m = re.search(r"SPECS: \[\(&str, &str\); (\d+)\]", rs)
    assert m is not None and int(m.group(1)) == len(py)
