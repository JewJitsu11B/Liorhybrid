"""Coalition certificates (TU games, the core; v0.1.8.1 step 5): producer, decoder, corpus and planted faults.

The Lean layer (decide +kernel on every corpus certificate and kernel fault, plus the Lean sabotage) runs in
tools/coop_faults.py --lean; it needs the built Lean library, so it is not part of this file."""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import coop, schema, specs  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies

ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=ENV, cwd=REPO, timeout=600)


def test_corpus_is_current() -> None:
    r = run("python/gen_coop_corpus.py", "--check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_faults_and_sabotage_python_layers() -> None:
    r = run("tools/coop_faults.py", "--sabotage")
    assert r.returncode == 0 and " FAIL=0" in r.stdout, r.stdout[-2000:]
    assert not list((REPO / "python").rglob(f"*_{SBT}_sabotage_tmp*"))


def _random_game(rng: random.Random, n: int) -> list[F]:
    return [F(0)] + [F(rng.randint(-2, 6), rng.choice([1, 2, 3])) for _ in range((1 << n) - 1)]


@pytest.mark.parametrize("n", [1, 2, 3])
def test_producer_exactly_one_answer(n: int) -> None:
    """On seeded random games exactly one of the two producers succeeds, and its witness is valid."""
    rng = random.Random(20261217 + n)
    for _ in range(150):
        v = _random_game(rng, n)
        member = empty = None
        try:
            member = coop.core_point(v, n)
        except ValueError:
            pass
        try:
            empty = coop.balanced_weights(v, n)
        except ValueError:
            pass
        assert (member is None) != (empty is None), v
        if member is not None:
            assert coop.in_core(v, member)
        else:
            assert empty is not None and coop.is_balanced_gap(v, empty, n)


def test_known_answers() -> None:
    glove = [F(t) for t in (0, 0, 0, 1, 0, 1, 0, 1)]
    maj = [F(t) for t in (0, 0, 0, 1, 0, 1, 1, 1)]
    assert coop.core_point(glove, 3) == [1, 0, 0]
    assert coop.balanced_weights(maj, 3) == [(3, F(1, 2)), (5, F(1, 2)), (6, F(1, 2))]
    with pytest.raises(ValueError, match="empty"):
        coop.core_point(maj, 3)
    with pytest.raises(ValueError, match="nonempty"):
        coop.balanced_weights(glove, 3)
    with pytest.raises(ValueError, match="empty coalition"):
        coop.balancedness([F(1)] + glove[1:], 3)


def test_producer_refuses_false_witnesses() -> None:
    glove = [F(t) for t in (0, 0, 0, 1, 0, 1, 0, 1)]
    with pytest.raises(schema.SchemaError, match="not in the core"):
        specs.produce("Q.coop_core_member", 3, glove, [F(0), F(1), F(0)])
    with pytest.raises(schema.SchemaError, match="strict gap"):
        specs.produce("Q.coop_core_empty", 3, glove, [(7, F(1))])


@pytest.mark.parametrize("bad, reason", [
    ({"n": 0}, "n must be an integer"),
    ({"n": True}, "n must be an integer"),
    ({"v": ["0"] * 7}, "v must list 2^n = 8 values"),
    ({"v": ["0"] * 7 + [1]}, "not a canonical rational string"),
    ({"lambda": []}, "nonempty list"),
    ({"lambda": [[3, "1/2", "x"]]}, "pair"),
    ({"lambda": [["3", "1/2"]]}, "mask must be an integer"),
    ({"lambda": [[3, 0.5]]}, "not a canonical rational string"),
    ({"lambda": [[3, "2/4"]]}, "lowest terms"),
])
def test_decoder_refuses(bad: dict[str, object], reason: str) -> None:
    data: dict[str, object] = {"n": 3, "v": ["0", "0", "0", "1", "0", "1", "1", "1"],
                               "lambda": [[3, "1/2"], [5, "1/2"], [6, "1/2"]], **bad}
    with pytest.raises(schema.SchemaError, match=re.escape(reason)):
        specs.get("Q.coop_core_empty").render(data, None, "auto")


def test_emitted_lean_names_the_proved_claims() -> None:
    c = json.loads((REPO / "python" / "corpus" / "coop" / "majority_three_empty.json").read_text())
    body = specs.get(c["spec_id"]).render(c["data"], None, "auto")
    assert "theorem result : ∀ x : Fin 3 → ℝ, ¬ Custodes.Games.InCore (Custodes.Games.rg v) x" in body
    assert "Custodes.Games.coreEmpty_sound cert" in body
    c = json.loads((REPO / "python" / "corpus" / "coop" / "glove_one_left_two_right.json").read_text())
    body = specs.get(c["spec_id"]).render(c["data"], None, "auto")
    assert "theorem result : Custodes.Games.InCore (Custodes.Games.rg v) (Custodes.LP.rv x)" in body
