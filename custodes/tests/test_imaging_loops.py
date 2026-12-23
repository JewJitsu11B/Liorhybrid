"""Registrations of images around a loop (v0.1.9 step 11): the independent re-check python/check_imaging_loops.py with its
planted false claims, the nine decision certificates of python/corpus/imaging_decision with their sidecars and their generator,
and the statements of lean/Custodes/Imaging/Loop.lean. The fast tests read the module only as text. The lean_kernel tests at the
end compile it, read the axioms of every theorem and compare every declaration with the pinned one.

The readers of both pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there by
path. A change of a statement or a definition changes both pin files in the same commit. If only the hash in the last line of
the text pin differs, a proof changed: read the diff of the module before the new hash goes into the pin."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction as F
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import schema  # noqa: E402
from gates.common import toml_loads  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SCRIPT = ROOT / "python" / "check_imaging_loops.py"
GENERATOR = ROOT / "python" / "gen_imaging_decision_corpus.py"
CORPUS = ROOT / "python" / "corpus" / "imaging_decision"
LEAN = ROOT / "lean" / "Custodes" / "Imaging" / "Loop.lean"
PINS = Path(__file__).resolve().parent / "fixtures" / "imaging_loops"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"
SPACE = "Custodes.Imaging.Loop"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_imaging_loops_under_test")
GEN = load(GENERATOR, "gen_imaging_decision_corpus_under_test")
PIN = load(Path(__file__).resolve().with_name("test_image_dynamics.py"), "pin_readers_for_imaging_loops")
setattr(PIN, "LEAN", LEAN)      # its readers of the module's text (`lean_text`, `swapped`) read the module of this step
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib


def run(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=300)


# ------------------------------------------------------------------------------------------- the claims of the script

def reason(base: str, changes: dict[str, Any]) -> str | None:
    """The word before the colon, or None when the claim is decided true."""
    why = CHK.recheck(CHK.altered(CHK.CLAIMS[base], changes))
    return None if why is None else str(why).split(":")[0]


def test_the_script_passes_with_its_counts() -> None:
    r = run(SCRIPT)
    assert r.returncode == 0 and r.stdout == f"PASS={7 + 6 + 10} FAIL=0\n", r.stdout + r.stderr    # claims, general, planted


def test_every_planted_claim_is_refused_for_its_named_reason() -> None:
    assert [(p[0], p[2]) for p in CHK.PLANTED] == [
        ("swapped_steps_as_closing", "loop_mismatch"), ("open_loop_backward", "loop_mismatch"), ("mirror_as_closing", "loop_mismatch"),
        ("turn_with_old_inverse", "inverse_wrong"), ("path_as_a_loop", "not_a_loop"), ("frames_the_other_way", "frames_miss_pair"),
        ("sections_as_closing", "misclosure"), ("routes_as_agreeing", "misclosure"), ("weights_without_a_sign", "dual_not_closed"),
        ("quarter_pixel", "misclosure_above_bound")]
    for name, _how, want, base in CHK.PLANTED:
        assert reason(base, CHK.CHANGES[name]) == want, name
    assert list(CHK.CHANGES) == [p[0] for p in CHK.PLANTED]
    assert not {p[0] for p in CHK.PLANTED} & {p.stem for p in CORPUS.glob("*.json")}       # the audit asks tags of such names


def test_the_planted_claims_can_be_read_without_running_the_script() -> None:
    """The audit takes a list that is no literal for none at all, and says nothing."""
    found = [n.value for n in ast.parse(SCRIPT.read_text(encoding="utf-8")).body if isinstance(n, ast.AnnAssign) and n.value is not None
             and isinstance(n.target, ast.Name) and n.target.id == "PLANTED"]
    assert [ast.literal_eval(x) for x in found] == [CHK.PLANTED]


ONE, TURN, SHIFT, SWAPPED = CHK.ONE, CHK.TURN, CHK.SHIFT, CHK.SWAPPED
rows, fr = CHK.rows, CHK.fr


Rows = tuple[tuple[F, ...], ...]


def times(a: Rows, b: Rows) -> Rows:
    return tuple(tuple(sum((a[i][k] * b[k][j] for k in range(3)), F(0)) for j in range(3)) for i in range(3))


def constant(x: object, y: object) -> object:
    """The map that brings every point to (x, y)."""
    return rows(0, 0, x, 0, 0, y, 0, 0, 1)


# (label, the true claim it is made from, the changes, the named reason or None)
FURTHER: list[tuple[str, str, dict[str, Any], str | None]] = [
    ("another start", "open_loop", {"path": (1, 2, 0, 1), "loop": rows(1, 0, "2/5", 0, 1, "4/5", 0, 0, 1)}, None),
    ("another start, old shift", "open_loop", {"path": (1, 2, 0, 1)}, "loop_mismatch"),
    ("the other way round", "open_loop", {"path": (0, 2, 1, 0), "loop": rows(1, 0, "2/5", 0, 1, "-4/5", 0, 0, 1)}, None),
    ("closing from anywhere", "closing_loop", {"path": (2, 1, 0, 2)}, None),
    ("one pair there and back", "closing_loop", {"path": (0, 1, 0)}, "not_a_loop"),
    ("every pair twice", "closing_loop", {"path": (0, 1, 2, 0, 1, 2, 0)}, "not_a_loop"),
    ("every pair once, not closed", "closing_loop", {"path": (0, 1, 2, 3)}, "not_a_loop"),
    ("no path", "closing_loop", {"path": ()}, "malformed"),
    ("no frames for a closing loop", "closing_loop", {"frames": None}, "common_frames_exist"),
    ("frames for the open loop", "open_loop", {"frames": CHK.CLAIMS["closing_loop"]["frames"]}, "frames_miss_pair"),
    ("frames that bring all points to one", "closing_loop",
     {"frames": (constant("3/5", "4/5"), constant(1, 0), constant(0, 0))}, "frame_without_inverse"),
    ("two frames", "closing_loop", {"frames": (ONE, TURN[1])}, "malformed"),
    ("frames seen from elsewhere", "closing_loop",
     {"frames": tuple(times(h, rows(-1, 1, 1, 2, 2, -2, 0, 0, 1)) for h in CHK.CLAIMS["closing_loop"]["frames"])}, None),
    ("a frame whose last row is not 0, 0, 1", "closing_loop",
     {"frames": (rows(1, 0, 0, 0, 1, 0, 0, 0, 2), *CHK.CLAIMS["closing_loop"]["frames"][1:])}, "not_affine"),
    ("last row not 0, 0, 1", "closing_loop", {"registrations": {(0, 1): (rows(1, 0, 0, 0, 1, 0, 0, 0, 2), ONE)}}, "not_affine"),
    ("inverse of another turn", "open_loop", {"registrations": {(0, 1): (TURN[0], TURN[0])}}, "inverse_wrong"),
    ("a pair too many", "closing_loop", {"registrations": {(2, 1): SHIFT}}, "malformed"),
    ("a number in floating point", "closing_loop", {"loop": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))}, "malformed"),
    ("a truth value as a number", "closing_loop", {"loop": ((True, False, False), (False, True, False), (False, False, True))}, "malformed"),
    ("two rows", "closing_loop", {"loop": ONE[:2]}, "malformed"),
    ("a key too many", "closing_loop", {"note": "right"}, "malformed"),
    ("no known kind", "closing_loop", {"kind": "loops"}, "unknown_claim"),
    ("doubled weights", "serial_sections_do_not_close", {"weights": fr(2, 2, -2), "misclosure": F(3)}, None),
    ("weights of the loop run backward", "serial_sections_do_not_close", {"weights": fr(-1, -1, 1), "misclosure": F(-3, 2)}, None),
    ("sign of the misclosure", "serial_sections_do_not_close", {"misclosure": F(-3, 2)}, "misclosure"),
    ("no weights", "serial_sections_do_not_close", {"weights": fr(0, 0, 0), "misclosure": F(0)}, "dual_not_closed"),
    ("two weights", "serial_sections_do_not_close", {"weights": fr(1, 1)}, "malformed"),
    ("offsets in floating point", "serial_sections_do_not_close", {"offsets": (1.0, 0.5, 0.0)}, "malformed"),
    ("whole number that is no Fraction", "routes_disagree", {"misclosure": 1}, "malformed"),
    ("no placement although one fits", "serial_sections_close", {"placement": None}, "placement_exists"),
    ("a placement that misses", "routes_agree", {"placement": fr(0, 1, 2, 4)}, "placement_misses_pair"),
    ("another origin", "routes_agree", {"placement": fr(5, 6, 7, 8)}, None),
    ("the pairs are not connected", "routes_disagree", {"pairs": ((0, 1), (1, 0), (2, 3), (3, 2))}, "not_connected"),
    ("a pair twice", "routes_disagree", {"pairs": ((0, 1), (1, 2), (2, 3), (2, 3))}, "malformed"),
    ("every pair leads back to section 0, weights below 1", "serial_sections_do_not_close",
     {"pairs": ((1, 0), (2, 0), (1, 2)), "weights": fr("1/2", "-1/2", "-1/2"), "misclosure": F(1, 4)}, None),
    ("a bound that is not the best", "serial_sections_best", {"bound": F(3, 4)}, "bound_not_best"),
    ("weights run backward, the same bound", "serial_sections_best", {"weights": fr(-1, -1, 1)}, None),
    ("a placement outside the bound", "serial_sections_best", {"placement": fr(0, 1, "3/2")}, "placement_misses_pair"),
    ("a bound without a placement", "serial_sections_best", {"placement": None}, "placement_misses_pair"),
]


@pytest.mark.parametrize("label,base,changes,want", FURTHER, ids=[f[0] for f in FURTHER])
def test_a_further_claim_is_decided(label: str, base: str, changes: dict[str, Any], want: str | None) -> None:
    assert reason(base, changes) == want, label


def test_a_missing_key_is_malformed() -> None:
    for claim in CHK.CLAIMS.values():
        for key in claim:
            assert str(CHK.recheck({k: v for k, v in claim.items() if k != key})).startswith("malformed:"), key


def test_the_decisions_agree_with_products_of_matrices() -> None:
    """Random registrations; here they are multiplied, which the script never does."""
    rng = random.Random(11)
    parts = [TURN, TURN[::-1], SHIFT, SHIFT[::-1], CHK.MIRROR, (rows(1, 1, 0, 0, 1, 0, 0, 0, 1), rows(1, -1, 0, 0, 1, 0, 0, 0, 1)),
             (rows(2, 0, 0, 0, 1, "1/3", 0, 0, 1), rows("1/2", 0, 0, 0, 1, "-1/3", 0, 0, 1))]

    def both() -> tuple[Rows, Rows]:
        a, b = ONE, ONE
        for m, inverse in rng.choices(parts, k=rng.randint(1, 4)):
            a, b = times(a, m), times(inverse, b)
        return a, b
    seen = {True: 0, False: 0}
    for k in range(400):
        x, y = both(), both()
        composed = times(x[0], y[0]), times(y[1], x[1])
        z = [composed, (times(y[0], x[0]), times(x[1], y[1])), both()][k % 3]
        closes = z[0] == composed[0]
        seen[closes] += 1
        frames = (ONE, x[1], composed[1])
        claim = {"kind": "loop", "registrations": {(0, 1): x, (1, 2): y, (0, 2): z}, "path": (0, 1, 2, 0),
                 "loop": times(times(x[0], y[0]), z[1]), "frames": frames if closes else None}
        assert CHK.recheck(claim) is None
        other = str(CHK.recheck({**claim, "frames": None if closes else frames}))
        assert other.startswith("common_frames_exist:" if closes else "frames_miss_pair:"), other
        if not closes:
            assert str(CHK.recheck({**claim, "loop": ONE})).startswith("loop_mismatch:")
    assert min(seen.values()) > 100, seen


SCRIPT_SABOTAGE = [
    ("product right to left", "        for pair, forward in reversed(steps):\n", "        for pair, forward in steps:\n",
     "FAIL closing_loop: loop_mismatch"),
    ("last edge forward", "registrations[pair][0 if forward else 1]", "registrations[pair][0]", "FAIL closing_loop: loop_mismatch"),
    ("compared on one point", "for p in POINTS)", "for p in POINTS[:1])",
     "mirror_as_closing/loop_that_keeps_a_line_offered_as_closing: expected loop_mismatch, got None"),
    ("compared on two points", "for p in POINTS)", "for p in POINTS[:2])", "expected loop_mismatch, got frames_miss_pair"),
    ("bound without the absolute value", "    return abs(weighted(weights, offsets)) / ", "    return weighted(weights, offsets) / ",
     "for each of the 27 offsets some placement reaches the bound"),
    ("inverse not multiplied out", "        if not (product_is_one(a, b) and product_is_one(b, a)):\n", "        if False:\n",
     "expected inverse_wrong, got loop_mismatch"),
    ("any walk is a loop", "    return steps if path[0] == path[-1] and sorted(p for p, _ in steps) == sorted(pairs) else None\n",
     "    return steps\n", "expected not_a_loop, got loop_mismatch"),
    ("frames not compared", "        if not same(h[i], after(move(a), h[j])):\n", "        if False:\n", "expected frames_miss_pair, got None"),
    ("composed the other way", "closes = same(after(x, y), z)", "closes = same(after(y, x), z)", "the loop and the composed registration disagree"),
    ("misclosure not compared", "    if around != c[\"misclosure\"]:\n", "    if False:\n", "expected misclosure, got placement_misses_pair"),
    ("weights need not cancel", "    if not any(weights) or not cancels(weights, pairs, n):\n", "    if False:\n",
     "expected dual_not_closed, got None"),
    ("bound not compared", "        if bound < least:\n", "        if False:\n", "expected misclosure_above_bound, got placement_misses_pair"),
    ("frames of permutations", "closes = z == then(x, y)", "closes = z == then(y, x)", "FAIL closes_iff"),
    ("two pairs in the bound", "around <= 3 * largest(", "around <= 2 * largest(", "FAIL misclosure_bound: the misclosure is at most"),
    ("planted reason not compared", "ok(why is not None and why.startswith(want + \":\")", "ok(why is None and why != want",
     "planted swapped_steps_as_closing"),
]


@pytest.mark.parametrize("label,old,new,seen", SCRIPT_SABOTAGE, ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(label: str, old: str, new: str, seen: str) -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1, label
    sab = sbt.outside("check_imaging_loops")
    try:
        sab.write_text(sbt.stub(src.replace(old, new), SCRIPT), encoding="utf-8")
        r = run(sab)
    finally:
        sab.unlink(missing_ok=True)
    assert r.returncode == 1 and seen in r.stdout + r.stderr, (label, r.stdout[-900:], r.stderr[-500:])


# ------------------------------------------------------------------------------------------- the decision certificates

def certificate(stem: str) -> dict[str, Any]:
    return dict(json.loads((CORPUS / f"{stem}.json").read_text(encoding="utf-8")))


def sidecar(stem: str) -> dict[str, Any]:
    return dict(toml_loads((CORPUS / f"{stem}.meta.toml").read_text(encoding="utf-8")))


# what each entry must hold: threshold, band or bands at quality 80, answer
LIMITS: dict[str, tuple[int, list[tuple[int, int]], str]] = {
    "format_a_abstain": (8, [(5, 12)], "abstain"), "format_a_accept": (4, [(5, 12)], "accept"),
    "format_a_reject": (13, [(5, 12)], "reject"), "format_b_reject": (10, [(3, 9)], "reject"),
    "formats_contrast_abstain": (0, [(5, 12), (3, 9)], "abstain"), "formats_contrast_tie": (9, [(5, 12), (3, 9)], "abstain"),
    "formats_contrast_reject": (10, [(5, 12), (3, 9)], "reject")}
CHOICES = {"pareto_dominated": (0, "dominated"), "pareto_efficient": (2, "efficient")}


def band(stratum: dict[str, Any], x: int) -> tuple[int, int]:
    """Falling with the quality: at x at most every value at a lower quality, at least every value at a higher one."""
    assert stratum["d"] == [["0" if p <= q else "inf" for q in range(3)] for p in range(3)]
    at = {p: int(v) for p, v in zip(stratum["pts"], stratum["vals"], strict=True)}
    return max(v for p, v in at.items() if p >= x), min(v for p, v in at.items() if p <= x)


def answer(tau: int, bands: list[tuple[int, int]]) -> str:
    """The error, or the first minus the second, against the threshold; a value at the threshold decides nothing."""
    (low, high), *second = bands
    if second:
        low, high = low - second[0][1], high - second[0][0]
    return "accept" if tau < low else "reject" if high < tau else "abstain"


def test_the_corpus_holds_the_nine_entries_and_nothing_else() -> None:
    assert sorted(p.name for p in CORPUS.iterdir()) == sorted(f"{s}{x}" for s in [*LIMITS, *CHOICES] for x in (".json", ".meta.toml"))


@pytest.mark.parametrize("stem", LIMITS)
def test_a_limit_is_decided_again(stem: str) -> None:
    tau, bands, verdict = LIMITS[stem]
    data, side = certificate(stem)["data"], sidecar(stem)
    strata = data["strata"] if len(bands) == 2 else [data["stratum"]]
    assert (data["x"], data["tau"], [band(s, 1) for s in strata]) == (1, str(tau), bands)
    assert [data[k] for k in (("L1", "U1", "L2", "U2") if len(bands) == 2 else ("L", "U"))] == [str(v) for b in bands for v in b]
    assert answer(tau, bands) == data["verdict"] == side["expected_verdict"] == verdict
    claim, meaning = str(side["claim"]).split(" Here accept means that the error ")
    assert claim.endswith(f": {verdict}.") and f"threshold {tau}" in claim
    assert all(f"between {a} and {b} " in claim for a, b in bands) and claim.startswith("With the declared largest errors ")
    assert all(f"{v} at quality {(70, 80, 90)[p]}" in claim for s in strata for p, v in zip(s["pts"], s["vals"], strict=True))
    assert meaning.startswith("is above the threshold, so for a limit on the error" if len(bands) == 1 else
                              "of A is above that of B by more than the threshold, so for a limit on this difference")
    assert meaning.endswith("the good answer is reject.")
    assert "the largest error does not rise with the quality" in side["assumptions"] and "can violate" in side["assumptions"]


COSTS = {0: (5, 120, 8), 1: (5, 90, 8), 2: (3, 150, 12)}         # error in gray levels, kilobytes, milliseconds


@pytest.mark.parametrize("stem", CHOICES)
def test_a_choice_is_decided_again(stem: str) -> None:
    p, word = CHOICES[stem]
    data, side = certificate(stem)["data"], sidecar(stem)
    assert data["s"] == [3, 1, 1] and data["p"] == [p, 0, 0]
    assert data["u"] == [[str(-COSTS[q][k]) for q in range(3)] for k in range(3)]
    better = [q for q, c in COSTS.items() if c != COSTS[p] and all(a <= b for a, b in zip(c, COSTS[p], strict=True))]
    assert better == ([1] if word == "dominated" else []) and data.get("q") == ([1, 0, 0] if better else None)
    assert side["expected_verdict"] == word and side["claim"].startswith(f"The setting p{p} (error {COSTS[p][0]} gray levels, ")
    assert " Here an accepted certificate means that " in side["claim"]
    assert "each payoff is minus the cost" in side["assumptions"] and "one strategy each" in side["assumptions"]


@pytest.mark.parametrize("stem", [*LIMITS, *CHOICES])
def test_a_sidecar_calls_no_number_measured(stem: str) -> None:
    side = sidecar(stem)
    assert set(side) == {"spec_id", "source", "citation_status", "assumptions", "claim", "scope", "expected", "expected_verdict",
                         "e_source", "units"}
    assert (side["spec_id"], side["source"], side["citation_status"]) == (certificate(stem)["spec_id"], "constructed", "constructed")
    assert (side["expected"], side["e_source"]) == ("ACCEPT", "declared")
    assert side["scope"] == ("for the stated numbers and the stated assumption only; the numbers are declared, not measured, and no "
                             "real format is meant")
    rest = " ".join(str(v) for k, v in side.items() if k != "scope")
    assert not re.search(r"(?i)measur|observ|jpeg|webp|png|avif", rest), rest


def test_the_sidecars_are_the_read_ones() -> None:
    """A further sentence in a claim would pass the tests above: read all nine before a new hash goes in here."""
    text = b"".join(p.read_bytes() for p in sorted(CORPUS.glob("*.meta.toml")))
    assert hashlib.sha256(text).hexdigest() == "6b62b9425191c60fecc5ccfebca492eb16ff8531ff977cabbdbd2cd5bd7ae482"


NOT_REJECT = "verdict_mismatch: reported 'reject', decided 'abstain'"
# (label, entry, the changes of its data, the reason of the shipped re-check, what Z3 says)
CORRUPTED: list[tuple[str, str, dict[str, Any], str, str]] = [
    ("threshold inside the band as reject", "format_a_abstain", {"verdict": "reject"}, NOT_REJECT, "FAIL=1"),
    ("tie as reject", "format_a_abstain", {"tau": "12", "verdict": "reject"}, NOT_REJECT, "FAIL=1"),
    ("tie of two formats as reject", "formats_contrast_tie", {"verdict": "reject"}, NOT_REJECT, "FAIL=1"),
    # Z3 decides the verdict from the inputs and never reads the reported bounds
    ("upper bound 11", "format_a_abstain", {"U": "11"}, "bound_mismatch: U reported 11, recomputed 12", "FAIL=0"),
    ("values exchanged", "format_a_abstain", {"stratum": {**certificate("format_a_abstain")["data"]["stratum"], "vals": ["5", "12"]}},
     "inconsistent: ", "FAIL=1"),
    ("p2 as dominated by p1", "pareto_dominated", {"p": [2, 0, 0]}, "some outcome Pareto-dominates p", "FAIL=1"),
    ("p0 as efficient", "pareto_efficient", {"p": [0, 0, 0]}, "no outcome Pareto-dominates p", "FAIL=1"),
]


def shipped(stem: str) -> Path:
    return ROOT / "python" / ("check_games.py" if stem in CHOICES else "check_moderation.py")


@pytest.mark.parametrize("label,stem,changes,why,z3_says", CORRUPTED, ids=[c[0] for c in CORRUPTED])
def test_a_corrupted_certificate_is_refused(label: str, stem: str, changes: dict[str, Any], why: str, z3_says: str, tmp_path: Path) -> None:
    pytest.importorskip("z3")
    cert = certificate(stem)
    path = tmp_path / f"{stem}.json"
    path.write_text(json.dumps(schema.make(cert["spec_id"], "Q", {**cert["data"], **changes})), encoding="utf-8")
    r = run(shipped(stem), path)
    assert r.returncode == 1 and any(x.startswith("FAIL") and why in x for x in r.stdout.splitlines()), (label, r.stdout + r.stderr)
    r = run(ROOT / "tools" / "independent" / "z3_certs.py", "--cert", path)
    assert r.returncode == int(z3_says == "FAIL=1") and r.stdout.endswith(f"{z3_says}\n"), (label, r.stdout + r.stderr)


def test_the_shipped_checkers_and_z3_confirm_all_nine() -> None:
    pytest.importorskip("z3")
    # check_moderation.py adds its own seven planted certificates
    for script, stems, counts in (("check_moderation.py", LIMITS, "PASS=14 FAIL=0\n"), ("check_games.py", CHOICES, "PASS=3 FAIL=0\n")):
        r = run(ROOT / "python" / script, *(CORPUS / f"{s}.json" for s in stems))
        assert r.returncode == 0 and r.stdout.endswith(counts), r.stdout + r.stderr
    r = run(ROOT / "tools" / "independent" / "z3_certs.py", *(x for p in sorted(CORPUS.glob("*.json")) for x in ("--cert", p)))
    assert r.returncode == 0 and r.stdout.count("CONFIRMED") == 9 and r.stdout.endswith("PASS=9 FAIL=0\n"), r.stdout + r.stderr


# ------------------------------------------------------------------------------------------- the generator

@pytest.fixture
def regenerate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Callable[[], tuple[int, list[str]]]:
    """Runs `--check` on a copy of the corpus below tmp_path."""
    shutil.copytree(CORPUS, tmp_path / "corpus")
    monkeypatch.setattr(GEN, "OUT", tmp_path / "corpus")

    def check() -> tuple[int, list[str]]:
        rc = GEN.main(["--check"])
        return rc, capsys.readouterr().out.splitlines()
    return check


def test_the_corpus_is_what_the_generator_writes() -> None:
    r = run(GENERATOR, "--check")
    assert r.returncode == 0 and r.stdout == f"9 fixtures checked in {CORPUS}\n", r.stdout + r.stderr


def test_a_changed_number_is_stale(tmp_path: Path, regenerate: Callable[[], tuple[int, list[str]]]) -> None:
    """The first digit of every line that has one, one at a time."""
    last = f"9 fixtures checked in {tmp_path / 'corpus'}"
    assert regenerate() == (0, [last])
    n = 0
    for path in sorted((tmp_path / "corpus").iterdir()):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"(?m)^\D*?(\d)", text):
            at = m.start(1)
            path.write_text(text[:at] + str((int(text[at]) + 1) % 10) + text[at + 1:], encoding="utf-8")
            assert regenerate() == (1, [f"STALE {path.name}", last]), (path.name, m[0])
            n += 1
        path.write_text(text, encoding="utf-8")
    assert n > 100, n


def test_a_file_too_many_or_too_few_is_stale(tmp_path: Path, regenerate: Callable[[], tuple[int, list[str]]]) -> None:
    (tmp_path / "corpus" / "another.json").write_text("{}", encoding="utf-8")
    (tmp_path / "corpus" / "format_b_reject.json").unlink()
    rc, out = regenerate()
    assert rc == 1 and out[:2] == ["STALE format_b_reject.json", "STALE another.json"]


@pytest.mark.parametrize("change,message", [
    ({"tau": 12}, "found.*stated is.*record this as a finding"), ({"verdict": "accept"}, "found.*stated is.*record this as a finding"),
    ({"found": {"L": "5", "U": "11"}}, "found.*stated is.*record this as a finding")])
def test_the_generator_stops_when_a_producer_finds_something_else(change: dict[str, Any], message: str) -> None:
    entry = next(e for e in GEN.ENTRIES if e.name == "format_a_reject")
    with pytest.raises(SystemExit, match=message):
        GEN.render(entry._replace(**change))


def test_the_generator_stops_at_a_refused_input_and_at_a_false_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    dominated, efficient = GEN.ENTRIES[-2:]
    with pytest.raises(SystemExit, match="the producer refuses"):
        GEN.render(efficient._replace(about="0"))
    with pytest.raises(SystemExit, match="this sentence of the claim is not true"):
        GEN.choice_claim(efficient._replace(about="0"))
    with pytest.raises(SystemExit, match="this sentence of the claim is not true"):
        GEN.choice_claim(dominated._replace(found={"q": [2, 0, 0]}))
    with pytest.raises(SystemExit, match="this sentence of the claim is not true"):
        GEN.limit_claim(GEN.ENTRIES[0]._replace(tau=13))
    with pytest.raises(SystemExit, match="this sentence of the claim is not true"):
        GEN.contrast_claim(GEN.ENTRIES[6]._replace(tau=9))


# ------------------------------------------------------------------------------------------- the text of the module and its pin

def vector(xs: tuple[F, ...]) -> str:
    return f"![{', '.join(map(str, xs))}]"


def matrix(a: Any) -> str:
    return f"!![{'; '.join(', '.join(map(str, r)) for r in a)}]"


def differences(pairs: tuple[tuple[int, int], ...]) -> str:
    """The row of the pair (i, j) has -1 at i and 1 at j."""
    return matrix([[(j == v) - (i == v) for v in range(1 + max(map(max, pairs)))] for i, j in pairs])


def test_the_script_and_the_module_speak_of_the_same_numbers() -> None:
    c = CHK.CLAIMS
    apart, best, near = c["serial_sections_do_not_close"], c["serial_sections_best"], c["serial_sections_close"]
    routes, agree = c["routes_disagree"], c["routes_agree"]
    steps = CHK.walked(c["open_loop"]["path"], CHK.SECTIONS)
    (_, _, left), (_, _, up), _ = CHK.OPEN
    text = PIN.lean_text()
    for fragment in [
            f"def sections : Nerve 3 := ⟨[{', '.join(map(str, CHK.SECTIONS))}], []⟩",
            f"def around : List (Fin 3 × Bool) := [{', '.join(f'({j if f else i}, {str(f).lower()})' for (i, j), f in steps)}]",
            *(f"def {name} : Registration :=\n  ⟨{matrix(a)}, {matrix(b)}," for name, (a, b) in
              (("rot", CHK.TURN), ("direct", CHK.DIRECT), ("swapped", CHK.SWAPPED))),
            "def shift (x y : ℚ) : Registration :=\n  ⟨!![1, 0, x; 0, 1, y; 0, 0, 1], !![1, 0, -x; 0, 1, -y; 0, 0, 1],",
            f"0 around = shift ({left}) ({up}) ∧", f"*ᵥ ![x, y, 1] = ![x - {-left}, y + {up}, 1] := by",
            f"def d3 : Matrix (Fin 3) (Fin 3) ℚ := {differences(CHK.SECTIONS)}\n",
            f"def d4 : Matrix (Fin 4) (Fin 4) ℚ := {differences(CHK.ROUTES)}\n",
            *(f"({vector(x['weights'])} : Fin {n} → ℚ) ⬝ᵥ {vector(x['offsets'])} = {x['misclosure']} ∧ ¬ ∃ t : Fin {n} → ℚ, "
              f"d{n} *ᵥ t = {vector(x['offsets'])} :=" for n, x in ((3, apart), (4, routes))),
            *(f": d{n} *ᵥ {vector(x['placement'])} = {vector(x['offsets'])} := by" for n, x in ((3, near), (4, agree))),
            f"∃ e, {best['bound']} ≤ |(d3 *ᵥ t) e - ({vector(best['offsets'])} : Fin 3 → ℚ) e|",
            f"|(d3 *ᵥ {vector(best['placement'])}) e - ({vector(best['offsets'])} : Fin 3 → ℚ) e| ≤ {best['bound']} := by"]:
        assert text.count(fragment) == 1, fragment
    assert SHIFT == (rows(1, 0, 1, 0, 1, 0, 0, 0, 1), rows(1, 0, -1, 0, 1, 0, 0, 0, 1)) and text.count("(shift 1 0) direct) 0 around = 1 ∧") == 1
    assert set(c) <= set(re.findall(r"(?m)^theorem (\w+)", text))


def test_every_statement_in_the_text_is_the_pinned_one() -> None:
    text, pin = PIN.lean_text(), PIN.pinned(SOURCE_PIN)
    now = [*PIN.source_statements(text), PIN.code_line(text)]
    assert f"namespace {SPACE}" in now
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def stated_names(lines: list[str]) -> list[str]:
    return [m[1] for x in lines if (m := re.search(r"\b(?:theorem|lemma|def|abbrev) ([\w.]+)", x))]


def test_the_two_pins_name_the_same_declarations() -> None:
    text = stated_names(PIN.pinned(SOURCE_PIN))
    assert len(text) == len(set(text)) == 23
    lines = [x.split()[:2] for x in PIN.pinned(ELABORATED_PIN)]
    assert {name.removeprefix(f"{SPACE}.") for kind, name in lines if kind in ("theorem", "def", "axiom", "other")} == set(text)
    assert set(text) <= {name.removeprefix(f"{SPACE}.") for kind, name in lines if kind == "explicit"}


def test_the_text_has_no_open_proof_and_no_quotation_mark() -> None:
    assert not re.search(r"""["«»]|sorry|admit|native_decide|\baxiom\b""", PIN.lean_text())


# (label, the declarations whose pins must differ, the changes): weaker statements with their proofs repaired. Lean accepts the
# module with all of them at once and with the standard axioms (a lean_kernel test below), so only the pins tell.
OPEN_FRAMES = """ ∧
      ¬ IsTrivial sections (pairs rot (shift 1 0) swapped) :=
  ⟨Units.ext (by decide +kernel), Units.ext (by decide +kernel), fun h =>
    absurd (congrArg Units.val ((closes_iff _ _ _).1 h)) (by decide +kernel)⟩
"""
OTHER_DIRECTION = """  · rintro rfl
    refine ⟨![1, x⁻¹, (x * y)⁻¹], ?_⟩
    intro e he
    simp only [sections, List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl <;> simp [pairs]
"""
WEAKENED: list[tuple[str, list[str], list[tuple[str, str]]]] = [
    ("images only of injective maps", ["hol_map"], [
        ("theorem hol_map {n : ℕ} (φ : G →* H) (g", "theorem hol_map {n : ℕ} (φ : G →* H) (hφ : Function.Injective φ) (g"),
        ("hol_map φ g b p", "hol_map φ hφ g b p"), ("(by rw [hol_map]; intro h; exact hne", "(by rw [hol_map φ hφ]; intro h; exact hne")]),
    ("only onto the larger group", ["no_common_frame"], [
        ("(hφ : Function.Injective φ) : ¬", "(hφ : Function.Injective φ) (_hs : Function.Surjective φ) : ¬")]),
    ("one direction only", ["closes_iff", "closing_loop"], [
        ("(pairs x y z) ↔ z = x * y := by\n  constructor\n", "(pairs x y z) → z = x * y := by\n"), (OTHER_DIRECTION, ""),
        ("0 around = 1 ∧\n    IsTrivial sections (pairs rot (shift 1 0) direct) := by", "0 around = 1 := by"),
        ("mul_inv_cancel], (closes_iff _ _ _).2 h⟩", "mul_inv_cancel]⟩")]),
    ("open loop without its frames", ["open_loop"], [
        (OPEN_FRAMES, " :=\n  ⟨Units.ext (by decide +kernel), Units.ext (by decide +kernel)⟩\n"), ("rw [open_loop.2.1]", "rw [open_loop.2]")]),
    ("not every point", ["open_loop_moves_every_point"], [("moves_every_point (x y : ℚ) :", "moves_every_point (x y : ℚ) (_h : x ≠ y) :")]),
    ("only errors above 0", ["misclosure_bound"], [("(ε : ℚ) (h :", "(ε : ℚ) (_h : 0 < ε) (h :")]),
    ("some misclosure", ["serial_sections_do_not_close"], [("⬝ᵥ ![1, 1/2, 0] = 3/2 ∧", "⬝ᵥ ![1, 1/2, 0] ≠ 0 ∧")]),
    ("some difference", ["routes_disagree"], [("⬝ᵥ ![1, 1, 1, 2] = 1 ∧", "⬝ᵥ ![1, 1, 1, 2] ≠ 0 ∧")]),
    ("a quarter only", ["serial_sections_best"], [("∃ e, 1/2 ≤ |", "∃ e, 1/4 ≤ |")]),
    ("some placement", ["serial_sections_close"], [
        (": d3 *ᵥ ![0, 1, 3/2] = ![1, 1/2, 3/2] := by decide +kernel",
         ": ∃ t : Fin 3 → ℚ, d3 *ᵥ t = ![1, 1/2, 3/2] := ⟨![0, 1, 3/2], by decide +kernel⟩")]),
    ("some placement for both routes", ["routes_agree"], [
        (": d4 *ᵥ ![0, 1, 2, 3] = ![1, 1, 1, 3] := by decide +kernel",
         ": ∃ t : Fin 4 → ℚ, d4 *ᵥ t = ![1, 1, 1, 3] := ⟨![0, 1, 2, 3], by decide +kernel⟩")]),
]
# the other declarations: a change that Lean refuses, or that needs the theorems above changed with it
CHANGED: list[tuple[str, str, str, str]] = [
    ("triangle declared", "(0, 2)], []⟩", "(0, 2)], [(0, 1, 2)]⟩", "sections"),
    ("last step forward", "(0, false)]", "(0, true)]", "around"),
    ("direct registration left out", " else if i = 0 ∧ j = 2 then z else 1", " else 1", "pairs"),
    ("read from right to left", "0 around = x * y * z⁻¹ := by", "0 around = z⁻¹ * y * x := by", "hol_pairs"),
    ("real entries", "(Matrix (Fin 3) (Fin 3) ℚ)ˣ", "(Matrix (Fin 3) (Fin 3) ℝ)ˣ", "Registration"),
    ("shift to the other side", "⟨!![1, 0, x; 0, 1, y;", "⟨!![1, 0, -x; 0, 1, -y;", "shift"),
    ("turn to the other side", "⟨!![3/5, -4/5, 0; 4/5, 3/5, 0;", "⟨!![3/5, 4/5, 0; -4/5, 3/5, 0;", "rot"),
    ("composed in the wrong order", "⟨!![3/5, -4/5, 3/5; 4/5, 3/5, 4/5;", "⟨!![3/5, -4/5, 1; 4/5, 3/5, 0;", "direct"),
    ("composed in the right order", "⟨!![3/5, -4/5, 1; 4/5, 3/5, 0;", "⟨!![3/5, -4/5, 3/5; 4/5, 3/5, 4/5;", "swapped"),
    ("sign of the direct pair", "; 0, -1, 1; -1, 0, 1]", "; 0, -1, 1; 1, 0, -1]", "d3"),
    ("route of two steps", "0, 0, -1, 1; -1, 0, 0, 1]", "0, 0, -1, 1; -1, 0, 1, 0]", "d4"),
]


def test_the_tables_change_every_declaration() -> None:
    assert {*(n for _, names, _ in WEAKENED for n in names), *(c[3] for c in CHANGED)} == set(stated_names(PIN.pinned(SOURCE_PIN)))


@pytest.mark.parametrize("names,changes", [w[1:] for w in WEAKENED] + [([c[3]], [c[1:3]]) for c in CHANGED],
                         ids=[w[0] for w in WEAKENED] + [c[0] for c in CHANGED])
def test_a_changed_statement_is_seen_in_the_text(names: list[str], changes: list[tuple[str, str]]) -> None:
    now = PIN.source_statements(PIN.swapped(*changes))
    assert sorted(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in now])) == sorted(names)


# ------------------------------------------------------------------------------------------- the module compiles

def lean(name: str, text: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    copy = tmp_path / name
    copy.write_text(text, encoding="utf-8")
    return subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)


def axioms_in(out: str) -> dict[str, set[str]]:
    name = re.escape(SPACE) + r"\.([\w.]+)"
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in re.finditer(rf"'{name}' depends on axioms: \[([^\]]*)\]", out)}
    return found | {n: set() for n in re.findall(rf"'{name}' does not depend on any axioms", out)}


def read_by_lean(source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used) and returns Lean's exit code, the axioms of
    every theorem the source states, every declaration as Lean elaborates it, and the output."""
    names = re.findall(r"^theorem (\w+)", source, re.M)
    r = lean("LoopCopy.lean", source + "".join(f"\n#print axioms {SPACE}.{n}" for n in names) + PIN.PRINT_STATEMENTS, tmp_path)
    out = r.stdout + r.stderr
    found = axioms_in(out)
    assert set(found) == set(names) and len(names) == len(set(names)) > 0, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_lean_module_compiles_with_standard_axioms_only(tmp_path: Path) -> None:
    rc, axioms, stated, out = read_by_lean(PIN.lean_text(), tmp_path)
    assert rc == 0 and ": warning" not in out and ": error" not in out, out
    assert len(axioms) == 13 and {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = PIN.pinned(ELABORATED_PIN)
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """The frames of a closing loop replaced by `sorry`: Lean only warns and exits 0, so the axioms must tell."""
    rc, axioms, _, out = read_by_lean(PIN.swapped(("rfl <;> simp [pairs]\n", "rfl <;> sorry\n")), tmp_path)
    assert rc == 0, out
    assert {n for n, a in axioms.items() if "sorryAx" in a} == {"closes_iff", "closing_loop", "open_loop", "open_loop_moves_every_point"}, out


@pytest.mark.lean_kernel
@needs_mathlib
def test_weaker_statements_that_lean_accepts_are_caught(tmp_path: Path) -> None:
    """Every row of WEAKENED at once: Lean accepts the module with the standard axioms, and both pins name each change."""
    src = PIN.swapped(*(change for _, _, changes in WEAKENED for change in changes))
    rc, axioms, stated, out = read_by_lean(src, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    names = sorted(n for _, names, _ in WEAKENED for n in names)
    lost = {x.split()[1].removeprefix(f"{SPACE}.") for x in PIN.pinned(ELABORATED_PIN) if x not in stated}
    assert sorted(lost) == names, out
    assert sorted(stated_names([x for x in PIN.pinned(SOURCE_PIN)[:-1] if x not in PIN.source_statements(src)])) == names


# What the statements mean, that their hypotheses can be met, and that they are needed.
CASES = """
namespace Custodes.Imaging.Loop
open Matrix Custodes.NonAbelian

/-- What common frames are, written out: the three equations and nothing more. -/
theorem frames_written_out {G : Type*} [Group G] (x y z : G) : IsTrivial sections (pairs x y z) ↔
    ∃ h : Fin 3 → G, x = h 0 * (h 1)⁻¹ ∧ y = h 1 * (h 2)⁻¹ ∧ z = h 0 * (h 2)⁻¹ := by
  simp [IsTrivial, Cohom, sections, pairs]

/-- The order of the convention: the origin of section 2, carried into section 1 and then into section 0. -/
theorem origin_carried : (shift 1 0).val *ᵥ ![0, 0, 1] = ![1, 0, 1] ∧ rot.val *ᵥ ![1, 0, 1] = ![3/5, 4/5, 1] ∧
    direct.val *ᵥ ![0, 0, 1] = ![3/5, 4/5, 1] ∧ swapped.val *ᵥ ![0, 0, 1] = ![1, 0, 1] := by decide +kernel

/-- `no_common_frame` is met: the open loop has no common frames in any larger field either. -/
theorem open_in_a_larger_field (K : Type*) [Field K] [Algebra ℚ K] : ¬ IsTrivial sections (fun i j =>
    Units.map ((algebraMap ℚ K).mapMatrix (m := Fin 3)).toMonoidHom (pairs rot (shift 1 0) swapped i j)) :=
  no_common_frame (a := 0) (p := around) (by decide) (by decide)
    (by rw [open_loop.2.1]; exact fun h => absurd (congrArg Units.val h) (by decide +kernel)) _
    (Units.map_injective fun _ _ h => Matrix.map_injective (algebraMap ℚ K).injective h)

/-- An injective map is needed: the map to 1 gives every loop common frames. -/
theorem injective_is_needed : IsTrivial sections (fun i j => (1 : Registration →* Registration) (pairs rot (shift 1 0) swapped i j)) :=
  ⟨fun _ => 1, fun _ _ => by simp⟩

/-- The composed registration is not the product in the other order; the last line of this text claims that it is. -/
theorem composed_in_one_order_only : direct ≠ shift 1 0 * rot := fun h =>
  absurd (congrArg Units.val h) (by decide +kernel)

/-- The order matters exactly when the two registrations do not commute. -/
theorem other_order {G : Type*} [Group G] (x y : G) : IsTrivial sections (pairs x y (y * x)) ↔ y * x = x * y :=
  closes_iff x y (y * x)

/-- `misclosure_bound` is met, and its bound is reached. -/
theorem bound_is_reached : |(![1, 1, -1] : Fin 3 → ℚ) ⬝ᵥ ![1, 1/2, 0]| ≤ 1/2 * ∑ e, |(![1, 1, -1] : Fin 3 → ℚ) e| ∧
    |(![1, 1, -1] : Fin 3 → ℚ) ⬝ᵥ ![1, 1/2, 0]| = 1/2 * ∑ e, |(![1, 1, -1] : Fin 3 → ℚ) e| :=
  ⟨misclosure_bound d3 _ _ serial_sections_do_not_close.1 _ _ serial_sections_best.2, by decide +kernel⟩

/-- Weights that do not cancel are no witness: here every pair fits and the weighted sum is 4. -/
theorem weights_must_cancel : (∀ e, |(d3 *ᵥ ![0, 1, 2]) e - (![1, 1, 2] : Fin 3 → ℚ) e| ≤ 0) ∧
    ¬ |(![1, 1, 1] : Fin 3 → ℚ) ⬝ᵥ ![1, 1, 2]| ≤ 0 * ∑ e, |(![1, 1, 1] : Fin 3 → ℚ) e| := by decide +kernel

end Custodes.Imaging.Loop
"""
WRONG = f"open {SPACE} in\nexample : direct = shift 1 0 * rot := Units.ext (by decide +kernel)\n"


@pytest.mark.lean_kernel
@needs_mathlib
def test_the_statements_mean_what_they_say_and_need_their_hypotheses(tmp_path: Path) -> None:
    """The last line, whose opposite is proved above it, is the only one refused."""
    cases = re.findall(r"^theorem (\w+)", CASES, re.M)
    text = PIN.lean_text() + CASES + "".join(f"#print axioms {SPACE}.{n}\n" for n in cases)
    r = lean("Cases.lean", text + WRONG, tmp_path)
    assert r.returncode == 1 and re.findall(r"Cases\.lean:(\d+):\d+: error", r.stdout) == [str(text.count("\n") + 2)], r.stdout + r.stderr
    axioms = axioms_in(r.stdout)
    assert set(axioms) == set(cases) and all(a <= PIN.STANDARD for a in axioms.values()), r.stdout
