"""Seven legal ideas and their counterparts (v0.1.9 step LG): the independent re-check python/check_legal_pairs.py with its
planted false claims, and the statements of lean/Custodes/Legal/*.lean. The fast tests read the seven modules only as text. The
lean_kernel tests at the end compile them, read the axioms of every theorem and compare every declaration with the pinned one.

The readers of both pins are those of tests/test_image_dynamics.py, which holds their own tests; they are loaded from there by
path. Each pin file has one part for each module, under a line with its name. A change of a statement or a definition changes
both files in the same commit. If only the hash in the last line of a part of the text pin differs, a proof changed: read the
diff of the module before the new hash goes into the pin.

The script is pinned as well, one hash for each of its definitions (SCRIPT_PIN). If one differs, read the diff of that definition
first: a statement of the script that became weaker may still agree with itself."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402

SCRIPT = ROOT / "python" / "check_legal_pairs.py"
LEGAL = ROOT / "lean" / "Custodes" / "Legal"
MODULES = ["Challenge", "Evidence", "Custody", "Testimony", "Causation", "Appeal", "Burden"]
SPACE = "Custodes.Legal"
PINS = Path(__file__).resolve().parent / "fixtures" / "legal_pairs"
SOURCE_PIN = PINS / "source_statements.txt"
ELABORATED_PIN = PINS / "elaborated_statements.txt"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHK = load(SCRIPT, "check_legal_pairs_under_test")
PIN = load(Path(__file__).resolve().with_name("test_image_dynamics.py"), "pin_readers_for_legal_pairs")
needs_mathlib: pytest.MarkDecorator = PIN.needs_mathlib


# ------------------------------------------------------------------------------------------- the re-check

def test_the_script_passes_with_its_counts() -> None:
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout == f"PASS={84 + 14} FAIL=0\n", r.stdout + r.stderr      # true claims, planted ones


REASONS = {
    "no_question_is_needed": "question_needed", "long_sample_as_proof": "sample_misses",
    "taint_despite_a_source": "independent_source",
    "last_value_as_the_records": "collision_among_the_hashed",
    "three_agree_in_pairs": "whole_does_not_agree", "conflict_as_an_accusation": "no_one_singled_out",
    "two_fires_but_for": "harm_without_it_too", "risks_as_scope": "scope_left_open", "risks_as_cause": "cause_left_open",
    "second_look_for_free": "true_claim_refused", "errors_multiply": "shared_reason",
    "burden_without_a_world": "contradictory_evidence", "one_side_at_any_standard": "standard_below_one_half",
    "reused_as_pass": "reused_leaves_it_open"}


def test_every_planted_claim_is_refused_for_its_named_reason() -> None:
    assert {p[0]: p[2] for p in CHK.PLANTED} == REASONS and len(CHK.PLANTED) == len(REASONS)
    for name, _how, want, claim in CHK.PLANTED:
        why = CHK.recheck(claim)
        assert why is not None and why.startswith(want + ":"), (name, why)
    assert str(CHK.recheck(("no_such_statement", ()))).startswith("unknown_claim:")


def test_every_statement_of_the_script_is_claimed_or_planted() -> None:
    claimed, planted = {c[0] for c in CHK.CLAIMS}, {p[3][0] for p in CHK.PLANTED}
    assert claimed | planted == set(CHK.STATEMENTS) and not claimed & planted
    assert len(set(CHK.CLAIMS)) == len(CHK.CLAIMS) == 84


def test_a_comparison_sees_both_directions_and_both_answers() -> None:
    assert CHK.same("s", [(True, True, 0), (False, False, 1)]) is None
    assert CHK.same("s", [(True, False, 0)]) == "s: the sides are True and False for 0"
    assert CHK.same("s", [(False, True, 0)]) == "s: the sides are False and True for 0"
    for one in (True, False):
        assert str(CHK.same("s", [(one, one, 0)])).startswith("one_sided:")
    assert CHK.follows("f", [(True, True, 0), (False, False, 1)]) is None and CHK.follows("f", [(True, False, 0)]) == "f: 0"
    for nothing in ([], [(False, True, 0)]):
        assert str(CHK.follows("f", nothing)).startswith("premise_never_holds:")


def test_worked_cases() -> None:
    assert CHK.misses(0b0111, 4, 3) == 27                                          # three of four questions passed, three drawn
    assert CHK.shown(CHK.WITH_TIP, 1 << CHK.TIP) == 0b1110 and CHK.shown(CHK.SEARCH_ONLY, 1 << CHK.TIP) == 1 << CHK.TIP
    assert not CHK.derived(((0b10, 0), (0b01, 1)), 0, 0)                           # two items that only follow from each other
    everyone_but_one = (0b110, 0b101, 0b011)                                       # each witness says: the world is not mine
    assert CHK.conflicts(everyone_but_one, 0b111, 3) == [0b111]
    assert len(CHK.harms(3, True)) == 20 and all(CHK.monotone(h, 3) for h in CHK.harms(3, True))   # 20 monotone of the 256
    assert sum(CHK.monotone(h, 3) for h in CHK.harms(3, False)) == 20
    assert CHK.minimal(CHK.TWO_FIRES, CHK.BOTH) == [0b01, 0b10]
    assert CHK.risks(10)[3, 1] == {2, 3} and CHK.ends(3, 1, 10) == (CHK.Fraction(2, 3), 1)         # risks 0.3 and 0.1
    assert CHK.gate_is_burden() is None and CHK.LEAVES["WAIVED"] == CHK.LEAVES[None] == (0, 1)


def test_the_four_premises_are_needed() -> None:
    """Without its premise each of four sentences beside the theorems is false. The cases are those of the check of 23 December 2026."""
    # safe_iff: evidence that is not contradictory. This rule is safe, accepts wherever the burden is met, and accepts once more.
    claim, generous = 0b01, [ev for ev in range(4) if CHK.within(ev, 0b01)]
    assert all(claim >> w & 1 for ev in generous for w in CHK.members(ev))
    assert {ev for ev in range(4) if CHK.met(ev, claim)} < set(generous) and 0 in generous
    # independent_source_iff: taken off the list, not left out as a step. From 0 follows 1 and from 1 follows 2; 0 and 1 are listed.
    rules, items, t, e = ((0b001, 1), (0b010, 2)), 0b011, 1, 2
    assert not CHK.fruit(rules, items, t, e) and not CHK.derived(rules, items & ~(1 << t), e, 1 << t)
    # sample_never_proof: a claim that passes at least one question. One that fails them all survives no sample of one.
    assert CHK.misses(0, 2, 1) == 0 and CHK.misses(0b01, 2, 1) == 1
    # butFor_iff: the harm occurs. Where it never does, every act is in all of the zero minimal sufficient sets.
    never = 0
    assert CHK.monotone(never, 1) and CHK.minimal(never, 1) == [] and not CHK.but_for(never, 1, 0)


def test_a_collision_needs_two_different_inputs() -> None:
    """With one record and a hash that counts 0, 1, 0, a log compared with itself shows a collision only once it is long
    enough to hash two different pairs to one value."""
    for alike, collision, to_start, (h, d, log, _) in CHK.chained(3, 1, 3):
        if h == (1, 2, 2) and d == 0 and alike:
            assert collision == (len(log) == 3) and not to_start, log


# (label, old, new, what the output then says)
SCRIPT_SABOTAGE = [
    ("one question survived is enough", "    return all(table[c] >> q & 1 for q in members(asked))",
     "    return any(table[c] >> q & 1 for q in members(asked))", "survives_sound_iff"),
    ("one false claim caught is enough", "    return all(any(not table[c] >> q & 1", "    return any(any(not table[c] >> q & 1", "survives_sound_iff"),
    ("samples of one question", "for s in product(range(questions), repeat=n))", "for s in product(range(questions), repeat=min(n, 1)))",
     "sample_card"),
    ("verdict compared on equal records only", "if agree_on(r, s, admissible))", "if r == s)", "respects_iff"),
    ("one step of inference", "        if more == items:\n            return items\n", "        return more\n", "not_shown_iff"),
    ("every item that is shown is fruit", " and not shown(rules, items & ~(1 << t)) >> e & 1", "", "search_and_tip"),
    ("the way to the start value forgotten", "to_start = any(h[v * records + r] == d for v, r in pairs + others)", "to_start = False", "same_head"),
    ("the first pair only", "        pairs.append((start, r))\n", "        pairs = pairs or [(start, r)]\n", "chain_append"),
    ("true in every world", "    return any(all(t[i] >> w & 1 for i in members(group)) for w in range(worlds))",
     "    return all(all(t[i] >> w & 1 for i in members(group)) for w in range(worlds))", "smaller_groups_not_enough"),
    ("a conflict that is not smallest", " and all(consistent(t, m & ~(1 << i), worlds) for i in members(m))]", "]", "nobody_singled_out"),
    ("acts that protect", "for g in fewer if within(f, g)]", "for g in fewer]", "harm_iff_branch"),
    ("but-for without the harm", "done >> i & 1 and harm >> done & 1 and not harm", "done >> i & 1 and not harm", "but_for_is_ness"),
    ("a sufficient set that is not smallest", "if harm >> m & 1 and not any(harm >> (m & ~(1 << i)) & 1 for i in members(m))]",
     "if harm >> m & 1]", "ness_iff"),
    ("nobody harmed only without the conduct", "(always + only_with, always + only_without)", "(always + only_with, always)", "necessity_iff"),
    ("the whole harm in the scope", "    return sum(v[r] for r in members(scope))", "    return sum(v)", "scope_eq_iff"),
    ("scope not asked", "but_for(h, done, i) and bool(s >> i & 1)) for h, s in models)", "but_for(h, done, i)) for h, s in models)",
     "as a legal cause"),
    ("one checker is enough", "    return all(row >> c & 1 for row in table)", "    return any(row >> c & 1 for row in table)", "wrongly_upheld_iff"),
    ("errors do not multiply", "x == weight(w, e) * weight(u, f), (w, e, u, f, x))", "x == min(weight(w, e), weight(u, f)), (w, e, u, f, x))", "separate_sources"),
    ("no world has to be left open", "    return len(left) > 0 and all(", "    return all(", "not_both"),
    ("the standard itself is enough", "all(x > t for x in open_)", "all(x >= t for x in open_)", "both_at_iff"),
    ("reused as pass", "\"REUSED\": (0, 1)}", "\"REUSED\": (1,)}", "gate_is_burden"),
    ("one direction compared", "        if left != right:\n", "        if right and not left:\n",
     "planted reused_as_pass/warm_run_called_a_burden_of_proof: expected reused_leaves_it_open, got None"),
    ("conclusions not looked at", "        if premise and not conclusion:\n", "        if False:\n",
     "planted no_question_is_needed/complete_set_called_complete_without_any_one_question: expected question_needed, got None"),
    ("one answer taken for a comparison", "    return None if len(seen) == 2 else f\"one_sided", "    return None if len(seen) == 3 else f\"one_sided",
     "one_sided"),
    ("no claim decided", "    return STATEMENTS[name](*sizes)\n", "    return None\n",
     "planted two_fires_but_for/each_of_two_fires_called_a_but_for_cause: expected harm_without_it_too, got None"),
]


@pytest.mark.parametrize("label,old,new,seen", SCRIPT_SABOTAGE, ids=[s[0] for s in SCRIPT_SABOTAGE])
def test_a_weakened_script_fails(label: str, old: str, new: str, seen: str) -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1, label
    sab = sbt.outside("check_legal_pairs")
    try:
        sab.write_text(sbt.stub(src.replace(old, new), SCRIPT), encoding="utf-8")
        r = subprocess.run([sys.executable, str(sab)], capture_output=True, text=True, timeout=300)
    finally:
        sab.unlink(missing_ok=True)
    assert r.returncode == 1 and seen in r.stdout, (label, r.stdout[-1500:], r.stderr[-500:])


def test_no_side_of_a_true_statement_can_be_emptied(monkeypatch: pytest.MonkeyPatch) -> None:
    """In every claim, and in each comparison it makes, one side is replaced by an answer that is always the same. All are refused,
    so no statement of the script can lose its conclusion or its premise and still agree. None of them is decided as an "if"."""
    real = CHK.same
    calls = 0

    def emptied(nth: int, side: int, answer: bool) -> None:
        def same(name: str, cases: Iterable[tuple[bool, bool, object]]) -> str | None:
            nonlocal calls
            calls += 1
            if calls - 1 != nth:
                return cast("str | None", real(name, cases))
            return cast("str | None", real(name, ((answer if side == 0 else x, answer if side == 1 else y, case) for x, y, case in cases)))
        monkeypatch.setattr(CHK, "same", same)

    def never(name: str, cases: object) -> str | None:
        raise AssertionError(f"{name} is decided as an if")

    monkeypatch.setattr(CHK, "follows", never)
    for claim in CHK.CLAIMS:
        calls = 0
        emptied(-1, 0, True)
        assert CHK.recheck(claim) is None and calls > 0, claim
        for nth in range(calls):
            for side in (0, 1):
                for answer in (True, False):
                    calls = 0
                    emptied(nth, side, answer)
                    assert CHK.recheck(claim) is not None, (claim, nth, side, answer)


def changed(old: str, new: str) -> ModuleType:
    """The script with one place changed, in memory only."""
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1, old
    mod = ModuleType("check_legal_pairs_changed")
    exec(compile(src.replace(old, new), "check_legal_pairs_changed", "exec"), mod.__dict__)
    return mod


# (statement, what is weaker, old, new): the statement stays true as an "if" and says less, or a definition in it does
WEAKER_SCRIPT = [
    ("sample_never_proof", "any number of samples", "misses(p, questions, n) > 0, p != 0", "misses(p, questions, n) >= 0, p != 0"),
    ("complete_mono", "equal sets only", "within(asked, more), (asked, more))", "asked == more, (asked, more))"),
    ("complete_mono", "nothing kept", "all(complete(t, more, true) for t, true in worlds if", "all(True for t, true in worlds if"),
    ("sample_bound", "a bound for shorter samples", "found <= (1 - d) ** n * q ** n", "found <= (1 - d) ** min(n, 1) * q ** n"),
    ("first_bad_link", "a bad link, not the first", "if all(fits[:i + 1]) and stored[i + 1] !=", "if stored[i + 1] !="),
    ("first_loss", "some loss, not the first", "sum(all(p[:i + 1]) and not p[i + 1]", "sum(p[i] and not p[i + 1]"),
    ("same_head", "collisions not looked at", "kinds.setdefault((alike, collision, to_start), case)", "kinds.setdefault((alike, True, to_start), case)"),
    ("chain_append", "the pairs not looked at", "yield longer == (h[end * records + s], [*pairs, (end, s)])", "yield longer[0] == h[end * records + s]"),
    ("nobody_singled_out", "the others left out", "any(not t[i] >> w & 1 and all(t[j] >> w & 1 for j in members(m) if j != i) for w in range(worlds)) for i",
     "any(not t[i] >> w & 1 for w in range(worlds)) for i"),
    ("smaller_groups_not_enough", "few witnesses", "m == everyone, (n, m)) for n in", "m == everyone and n < 4, (n, m)) for n in"),
    ("fruit_of_fruit", "the inferences to p kept", "shown(tuple(r for r in rs if r[1] != p), a & ~(1 << p))", "shown(rs, a & ~(1 << p))"),
    ("fruit_of_fruit", "only p needs p", "needs_p & without_t == 0", "needs_p & without_t & 1 == 0"),
    ("but_for_is_ness", "the same acts only", "within(b, a), (a, b, i))", "a == b, (a, b, i))"),
    ("exists_ness", "all the acts done only", "any(h >> t & 1 and not h >> s & 1 for t in parts_of(a) for s in parts_of(t))", "bool(h >> a & 1 and not h & 1)"),
    ("scope_le", "with more room", "carried(v, s) <= carried(v, r)", "carried(v, s) <= carried(v, r) + 1"),
    ("necessity_ends", "one end only", "in zip((min, max), ends(p1, p0, parts))", "in zip((min, min), ends(p1, p0, parts))"),
    ("separate_sources", "errors at most multiply", "(both == x, x == weight(w, e) * weight(u, f)", "(both <= x, x == weight(w, e) * weight(u, f)"),
    ("separate_sources", "errors at least multiply", "(both == x, x == weight(w, e) * weight(u, f)", "(both >= x, x == weight(w, e) * weight(u, f)"),
    ("not_both", "nothing excluded", "not any(met(ev, c) and met(ev, d) for ev in range(1 << worlds))", "True"),
    ("met_mono", "the same evidence only", "more != 0 and within(more, ev), (ev, more))", "more == ev, (ev, more))"),
    ("met_at_of_le", "the same standard only", "s <= t, (s, t))", "s == t, (s, t))"),
]


@pytest.mark.parametrize("statement,label,old,new", WEAKER_SCRIPT, ids=[f"{w[0]}: {w[1]}" for w in WEAKER_SCRIPT])
def test_a_weaker_statement_of_the_script_is_refused(statement: str, label: str, old: str, new: str) -> None:
    mod = changed(old, new)
    assert any(mod.recheck(c) is not None for c in mod.CLAIMS if c[0] == statement), label


def definitions(source: str) -> dict[str, str]:
    """Every definition of the script, a function or a constant, with a hash of its text without the docstring and the line breaks;
    under "rest" the imports and the last lines. Comments beside a definition are not part of it, comments in it are."""
    lines, texts = source.splitlines(), dict[str, str]()
    for node in ast.parse(source).body:
        first, last = node.lineno - 1, node.end_lineno or node.lineno
        text, name = lines[first:last], "rest"
        if isinstance(node, ast.FunctionDef):
            name = node.name
            if ast.get_docstring(node) is not None:
                doc = node.body[0]
                text = lines[first:doc.lineno - 1] + lines[doc.end_lineno or doc.lineno:last]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            name = "+".join(ast.unparse(t) for t in targets).strip("()").replace(", ", "+")
        elif isinstance(node, ast.Expr):        # the text at the top
            continue
        assert name == "rest" or name not in texts, name
        texts[name] = " ".join([texts.get(name, ""), *text])
    return {n: hashlib.sha256(" ".join(t.split()).encode("utf-8")).hexdigest()[:12] for n, t in texts.items()}


SCRIPT_PIN: dict[str, str] = {x[:-13]: x[-12:] for x in """
rest:51e04c48982d Claim:b8b70085efec Inference:c1062f9d879e Step:e150386222a9 npass+nfail:78f4e72f1a42 ok:7afd1eff94c4 same:2b5c31d72234
follows:9656c3b52ed3 within:db3ff1389075 members:23e84b5bdcd6 parts_of:c79a078aef84 tables:ccddda7a28f5 survives:36a67a7f35b4
complete:1d17b7298bf9 survives_sound_iff:44a79c18e02e complete_mono:b9c9271756b0 complete_without_iff:b71f39b9b4b3
all_needed:d28e028d49b2 misses:6a498ab11f8c sample_card:0ff179ce4210 sample_bound:df671cf1417f sample_never_proof:2e633c2b967f
complete_without_any_one:d60cf929b5f1 long_sample_is_proof:b4cc7714c5d9 Records:4b62133482b3 verdicts:7f8094ef17ed agree_on:6c1eb63fb46c
respects:e388403989d7 respects_iff:6800975b6b4e respects_iff_update:91b895fbcbd4 systems:73883a518428 shown:c912f9f7f050
derived:7dd1cc943cd7 closed:2ffa04b7574c fruit:3e638eb52768 shown_mono:39a818970b29 not_shown_iff:292d6a458be5
independent_source_iff:5061465fd29b fruit_of_fruit:fa3187d886d9 SEARCH+TIP+PLACE+WEAPON:30855e4cb5d8 SEARCH_ONLY:a9de889e7018
WITH_TIP:7f18f971663d search_and_tip:ed0743788d81 tainted_item_is_lost:496134c5e722 hashes:27282ce8c61f lists:9bf512c0be64
walk:6f8464f317cd chained:42a5e1b203ac same_head:0f56285a15c8 chain_append:78b67f66ebeb first_loss:1e237d2ec91f
first_bad_link:30638d504453 same_value_same_records:23590a0a5373 families:b6733c6b3115 consistent:fc3d4836a6d7 conflicts:edaa7c76e064
consistent_mono:2eda7809847b consistent_iff:accecb222365 repair_iff:20ae7bf98a8a nobody_singled_out:57c5696f010d
smaller_groups_not_enough:6e74a6cc0f56 intervals_iff_pairs:6a9662c9432f pairs_are_enough:24de75582fec
conflict_names_the_wrong_one:9051a379f6a6 monotone:2d0170bb4ef6 harms:94bb881c0fac but_for:9b9d1fef30b7 ness:9eb74874d7a3
minimal:5e143b1b4a5b acts_cases:ea355e577804 exists_min_suff:90f5f5016db5 harm_iff_branch:16426b7a4a42 but_for_iff:3391a88e0936
ness_iff:fb9a73489b90 but_for_is_ness:039c2723ccc0 exists_ness:13c11cd09be5 alone_is_ness:20f3511d0f13 tests_agree_iff:e8855ce38f89
TWO_FIRES+BOTH:a49af0fde989 two_fires:e2d796b87da1 risks:a01d1c5e84a2 ends:f84c2ac08dc7 necessity_iff:24f16587fc74
necessity_ends:73afa762c84d upper_eq_one_iff:305ecdba9a33 necessity_identified_iff:edd0e8df9acf splits:e0b21c4b3908 carried:4fa010c38389
scope_le:28ea797cc547 scope_eq_iff:d0f822f1c7ed scope_range:01336f93a421 in_scope_after_trial:72ed7ca28759 scope_trial:baaf7e0edf38
left_open:6eec7bc09e26 cause_and_legal_cause:600560e94620 two_questions:3d80d8cecc2d each_fire_but_for:3cc81ab8cccc
risks_settle_scope:398c4fb00c31 risks_settle_cause:e95593fe9115 upheld:078e03dd98a3 wrongly_upheld_iff:b379979a1eb1
wrongly_refused_iff:ac6c9c103399 sound:00ff206e8397 sound_of_one:ec80664987cb sound_iff:5d398fd72574 deference:3b4a61473c3f
WEIGHTS:23038ff6e0c8 weight:74952f59234a separate_sources:10d42a9a152f shared_source:1498e4a7a748 second_look_is_free:a2a5a22a0ec1
errors_always_multiply:f87ff56c793f met:6b49ed2964ff sides:77c454710459 both_iff:ce9a8872a2d6 not_both:1176f267b5b7
safe_iff:27f0b05a7fed allocation_matters_iff:20d483859054 silence:748d4024d49b met_mono:76652c2ce419 met_at:3ef374e58994
probabilities:9304ca8cfb47 standards:84dbdf183fa6 met_at_of_le:cf7649a28cf9 both_at:617cbef1154e both_at_iff:d3f110e8b784
LEAVES:ca4df2846d15 COLD+WARM:45e350fb9e93 verdict_meets_burden:c763fc3c4b22 gate_is_burden:68b09e19be23
contradiction_meets_the_burden:12f691f6eae0 never_both_at_any_standard:3dcb3aea074b warm_gate_is_burden:16fca29e5813
STATEMENTS:edde99e5f144 CLAIMS:be0a0f9097b5 recheck:94ba0b6f86bf PLANTED:652c80abf22e main:b914fb0055fd
""".split()}


def test_every_definition_of_the_script_is_the_pinned_one() -> None:
    now = definitions(SCRIPT.read_text(encoding="utf-8"))
    assert now == SCRIPT_PIN, {"differs": " ".join(f"{n}:{h}" for n, h in now.items() if SCRIPT_PIN.get(n) != h), "gone": sorted(set(SCRIPT_PIN) - set(now))}
    assert set(CHK.STATEMENTS) | {"CLAIMS", "PLANTED", "STATEMENTS", "LEAVES", "WEIGHTS", "same", "follows", "recheck", "main"} <= set(SCRIPT_PIN)


@pytest.mark.parametrize("name,old,new", [
    ("CLAIMS", '("sample_card", (4, 4))', '("sample_card", (2, 2))'), ("WEIGHTS", "Fraction(1, 3), Fraction(1, 2)", "Fraction(1, 2)"),
    ("intervals_iff_pairs", "range(a, b + 1)", "range(a, b)"), ("sample_bound", "range(-3, 10)", "range(0, 2)"),
    ("both_iff", "both_iff(worlds: int) -> str | None:\n", "both_iff(worlds: int) -> str | None:\n    worlds = 1\n"),
    ("main", "    for claim in CLAIMS:\n", "    for claim in CLAIMS[:1] * len(CLAIMS):\n")])
def test_a_change_that_no_comparison_sees_is_seen_by_the_pin(name: str, old: str, new: str) -> None:
    """Sizes, weights and limits; the script still ends with the same line after each of these."""
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count(old) == 1, name
    now = definitions(src.replace(old, new))
    assert set(now) == set(SCRIPT_PIN) and [n for n in now if now[n] != SCRIPT_PIN[n]] == [name]


# ------------------------------------------------------------------------------------------- the statements are pinned

def text_of(module: str) -> str:
    return (LEGAL / f"{module}.lean").read_bytes().decode("utf-8")


def swapped(module: str, *pairs: tuple[str, str]) -> str:
    """The text of the module with each first part, which stands in it once, replaced by the second."""
    src = text_of(module)
    for old, new in pairs:
        assert src.count(old) == 1, (module, old)
        src = src.replace(old, new)
    return src


def parts(path: Path) -> dict[str, list[str]]:
    """The lines of a pin file for each module."""
    out: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := re.fullmatch(r"== (\w+)", line):
            assert m[1] not in out, line
            out[m[1]] = []
        else:
            out[list(out)[-1]].append(line)
    return out


def source_lines(source: str) -> list[str]:
    return [*PIN.source_statements(source), PIN.code_line(source)]


def test_the_folder_and_both_pins_have_the_seven_modules() -> None:
    assert sorted(p.name for p in LEGAL.iterdir()) == sorted(f"{m}.lean" for m in MODULES)
    assert list(parts(SOURCE_PIN)) == list(parts(ELABORATED_PIN)) == MODULES


@pytest.mark.parametrize("module", MODULES)
def test_every_statement_in_the_text_is_the_pinned_one(module: str) -> None:
    now, pin = source_lines(text_of(module)), parts(SOURCE_PIN)[module]
    assert now == pin, {"new": [x for x in now if x not in pin], "gone": [x for x in pin if x not in now]}


def names(lines: list[str]) -> list[str]:
    """What the text of a module declares, by the lines of its pin."""
    return [m[1] for x in lines if (m := re.search(r"\b(?:theorem|lemma|def|inductive) ([\w.]+)", x))]


# what Lean makes itself for the one inductive type and for the one recursive definition
MADE = {
    "Evidence": {f"Shown.{x}" for x in ("item", "step", "rec", "recOn", "casesOn", "brecOn", "below", "below.item", "below.step", "below.rec",
                                        "below.casesOn")},
    "Custody": {"inputs.eq_def"}}


@pytest.mark.parametrize("module", MODULES)
def test_the_two_pins_name_the_same_declarations(module: str) -> None:
    text = names(parts(SOURCE_PIN)[module])
    lines = [x.replace(f"{SPACE}.{module}.", "", 1).split()[:2] for x in parts(ELABORATED_PIN)[module]]
    lean = {name for kind, name in lines if kind not in ("part", "explicit", "equation")}
    assert lean == {*text, *MADE.get(module, set())} and len(text) == len(set(text))
    assert lean <= {name for kind, name in lines if kind == "explicit"}
    assert not [x for x in lines if x[0] == "axiom"]


@pytest.mark.parametrize("module", MODULES)
def test_the_imports_are_narrow(module: str) -> None:
    """Importing all of Mathlib is not accepted; only the module about the gate reads one of Custodiet's own."""
    imports = [x.removeprefix("import ") for x in parts(SOURCE_PIN)[module] if x.startswith("import ")]
    own = ["Custodes.Policy.Gate"] if module == "Burden" else []
    assert [x for x in imports if not x.startswith("Mathlib.")] == own and len(imports) > len(own)
    assert not {"Mathlib", "Mathlib.Tactic"} & set(imports)


@pytest.mark.parametrize("module", MODULES)
def test_every_module_says_where_the_comparison_ends(module: str) -> None:
    head = " ".join(text_of(module).split("-/")[0].split())
    for part in ("The legal idea.", "The counterpart.", "In Custodiet.", "Where the comparison ends.",
                 "states a counterpart, not the law, and gives no legal advice."):
        assert head.count(part) == 1, part


# (module, a sentence beside a theorem with the premise of that theorem, the form without it): the pins leave comments out
PREMISES = [
    ("Challenge", "no length of sample is proof against a claim that passes at least one question", "no length of sample is proof."),
    ("Challenge", "No number of sampled questions is proof against a claim that passes at least one question", "sampled questions is proof:"),
    ("Evidence", "is no fruit exactly when it can still be shown with `t` taken off the list", "when it has a derivation without `t`"),
    ("Evidence", "If it can be shown at all, it is fruit of `t` itself", "taint passes on"),
    ("Testimony", "Testimonies of finitely many witnesses can all be true exactly when", "/-- Testimonies can all be true"),
    ("Causation", "When no act protects and the harm occurs, but-for causes are the acts in every", "When no act protects, but-for causes"),
    ("Causation", "When the risk with the conduct is above 0, it and the risk without the conduct fix the range", "The risk with and the risk without"),
    ("Causation", "given the acts that were done, who is a but-for cause is settled", "`cause_settled`: who is a but-for cause"),
    ("Causation", "if some route is inside `S` and some route outside, then with the two risks", "about the scope: with the two risks"),
    ("Appeal", "when the second look errs wherever the first one does", "an error with one shared reason does not shrink"),
    ("Burden", "on evidence that is not contradictory, refusing in every other case is the most generous rule", "`safe_iff`: refusing in every"),
    ("Burden", "So on such evidence refusing in every other case is the most generous safe rule", "the burden is met: refusing in every"),
]


@pytest.mark.parametrize("module,sentence,without", PREMISES, ids=[f"{p[0]}: {p[1][:50]}" for p in PREMISES])
def test_a_sentence_beside_a_theorem_has_its_premise(module: str, sentence: str, without: str) -> None:
    text = " ".join(text_of(module).split())
    assert text.count(sentence) == 1 and without not in text


# (module, label, old, new, the declaration whose pin must differ)
WEAKENED = [
    ("Challenge", "one direction only", "(∀ c, Survives pass S c → c ∈ τ) ↔ Complete pass S τ :=",
     "Complete pass S τ → (∀ c, Survives pass S c → c ∈ τ) :=", "survives_sound_iff"),
    ("Challenge", "definition: one question is enough", "Prop := ∀ q ∈ S, pass c q\n", "Prop := ∃ q ∈ S, pass c q\n", "Survives"),
    ("Challenge", "definition: some false claim", "Prop := ∀ c ∉ τ, ∃ q ∈ S", "Prop := ∃ c ∉ τ, ∃ q ∈ S", "Complete"),
    ("Challenge", "a weaker bound", "≤ (1 - δ) ^ n * Fintype.card (Fin n → Q) :=", "≤ (1 - δ) ^ 0 * Fintype.card (Fin n → Q) :=", "sample_bound"),
    ("Challenge", "short samples only", "(h : pass c q) (n : ℕ) :", "(h : pass c q) (n : ℕ) (_ : n ≤ 5) :", "sample_never_proof"),
    ("Evidence", "the verdict of one record", "→ v r = v r'\n", "→ v r = v r\n", "Respects"),
    ("Evidence", "closed or not", "A ⊆ S ∧ Closed R S ∧ e ∉ S :=", "A ⊆ S ∧ e ∉ S :=", "not_shown_iff"),
    ("Evidence", "fruit without a derivation", "Prop := Shown R A e ∧ ¬Shown R (A \\ {t}) e", "Prop := ¬Shown R (A \\ {t}) e", "Fruit"),
    ("Evidence", "one premise is enough", "(∀ p ∈ ps, Shown R A p) → Shown R A e", "(∃ p ∈ ps, Shown R A p) → Shown R A e", "Shown"),
    ("Evidence", "the second story left out", "{0, 1} 0 3 ∧\n      ¬Fruit", "{0, 1} 0 3 ∨\n      ¬Fruit", "search_and_tip"),
    ("Custody", "a collision of a pair with itself", "p ≠ q ∧ H p.1 p.2 = H q.1 q.2", "H p.1 p.2 = H q.1 q.2", "same_head"),
    ("Custody", "a collision anywhere", "(∃ p ∈ inputs H d l, ∃ q ∈ inputs H d l', p ≠ q", "(∃ p, ∃ q, p ≠ q", "same_head"),
    ("Custody", "some loss, not the first", "∃ i < n, (∀ j ≤ i, P j) ∧ ¬P (i + 1)", "∃ i < n, P i ∧ ¬P (i + 1)", "first_loss"),
    ("Custody", "the start not hashed", "  | d, r :: l => (d, r) :: inputs (H d r) l", "  | d, _ :: l => inputs d l", "inputs"),
    ("Testimony", "a conflict that is not smallest", "¬Consistent T M ∧ ∀ i ∈ M, Consistent T (M.erase i)", "¬Consistent T M ∧ ∀ i ∈ M, i ∈ M", "Conflict"),
    ("Testimony", "one witness set aside", "∃ i ∈ M, i ∈ D :=", "∃ i ∈ M, i ∈ M :=", "repair_iff"),
    ("Testimony", "the others left out", "∃ w, w ∉ T i ∧ ∀ j ∈ M, j ≠ i → w ∈ T j :=", "∃ w, w ∉ T i :=", "nobody_singled_out"),
    ("Testimony", "few witnesses only", "theorem smaller_groups_not_enough (n : ℕ) :", "theorem smaller_groups_not_enough (n : ℕ) (_ : n ≤ 3) :",
     "smaller_groups_not_enough"),
    ("Causation", "but-for without the harm", "Prop := i ∈ A ∧ harm A ∧ ¬harm (A.erase i)", "Prop := i ∈ A ∧ ¬harm (A.erase i)", "ButFor"),
    ("Causation", "both tests taken for one", "↔ ∃! M, MinSuff harm A M :=", "↔ ∃ M, MinSuff harm A M :=", "tests_agree_iff"),
    ("Causation", "one fire", "(∀ i, ¬ButFor (fun", "(∃ i, ¬ButFor (fun", "two_fires"),
    ("Causation", "the upper end forgotten", "≤ c ∧ c ≤ min 1 ((1 - p₀) / p₁) := by", "≤ c ∧ c ≤ 1 := by", "necessity_iff"),
    ("Causation", "a law without the second risk", " ∧ ∑ b, j true b = p₁ ∧ ∑ a, j a true = p₀", " ∧ ∑ b, j true b = p₁", "IsCoupling"),
    ("Causation", "scope of the trial", "↔ 0 ≤ s ∧ s ≤ min p₁ (1 - p₀) := by", "→ 0 ≤ s := by", "scope_trial"),
    ("Causation", "scope not asked", "Prop := ButFor harm A i ∧ i ∈ scope", "Prop := ButFor harm A i", "LegalCause"),
    ("Causation", "one of the two questions", "∃ (harm : Finset Bool → Prop) (scope : Set Bool), true ∈ scope ∧ ¬LegalCause harm univ scope true :=",
     "∃ (harm : Finset Bool → Prop) (scope : Set Bool), ¬LegalCause harm univ scope true :=", "two_questions"),
    ("Appeal", "one checker upholds", "Prop := ∀ k, acc k c", "Prop := ∃ k, acc k c", "Upheld"),
    ("Appeal", "a bound for a product", "(∑ x, if e x then w x else 0) * ∑ y,", "(∑ x, if e x then w x else 0) + ∑ y,", "separate_sources"),
    ("Appeal", "one direction only", ": first c ∧ second c ↔ first c :=", ": first c ∧ second c → first c :=", "deference"),
    ("Burden", "no world left open", "Prop := ev.Nonempty ∧ ev ⊆ claim", "Prop := ev ⊆ claim", "Met"),
    ("Burden", "the standard itself is enough", "∀ x ∈ P, t < x\n", "∀ x ∈ P, t ≤ x\n", "MetAt"),
    ("Burden", "another mode of the gate", ": isOk .cold o = true ↔", ": isOk .warm o = true ↔", "gate_is_burden"),
    ("Burden", "skipped as shown", "  | some .pass => {true}\n", "  | some .pass => {true}\n  | some .skip => {true}\n", "leaves"),
    ("Burden", "a lower standard", "↔ t < 1 / 2 := by", "→ t < 1 := by", "both_at_iff"),
]


@pytest.mark.parametrize("module,label,old,new,name", WEAKENED, ids=[f"{w[0]}: {w[1]}" for w in WEAKENED])
def test_a_changed_statement_is_seen_in_the_text(module: str, label: str, old: str, new: str, name: str) -> None:
    now = source_lines(swapped(module, (old, new)))
    gone = [x for x in parts(SOURCE_PIN)[module][:-1] if x not in now]
    assert len(gone) == 1 and names(gone) == [name], (label, gone)


@pytest.mark.parametrize("module", MODULES)
def test_an_added_command_or_an_open_proof_is_seen_in_the_text(module: str) -> None:
    end, pin = f"\nend {SPACE}.{module}\n", parts(SOURCE_PIN)[module]
    for extra in ("axiom more : False", "theorem more : True := trivial", "attribute [simp] more"):
        assert extra.split(" :=")[0] in source_lines(swapped(module, (end, f"\n{extra}\n{end}")))
    start = text_of(module).rindex(":= ", 0, text_of(module).index(end))
    now = source_lines(f"{text_of(module)[:start]}:= sorry\n{end}")
    assert now != pin and now[-1] != pin[-1]


# ------------------------------------------------------------------------------------------- the modules compile

# the equations of what Lean makes for an inductive type cannot be asked for; the condition is that of Lean itself
OF_A_DEFINITION = "if c matches .defnInfo _ && !n.isInternalDetail"
REALIZED = " && (← getEnv).areRealizationsEnabledForConst n"


def print_statements() -> str:
    """The reader of declarations of tests/test_image_dynamics.py, with that condition also where it does not have it yet."""
    text = str(PIN.PRINT_STATEMENTS)
    assert text.count(OF_A_DEFINITION) == 1
    return text if REALIZED in text else text.replace(OF_A_DEFINITION, OF_A_DEFINITION + REALIZED)


def read_by_lean(module: str, source: str, tmp_path: Path) -> tuple[int, dict[str, set[str]], list[str], str]:
    """Compiles a copy of the module from its source (no .olean of it is used, those of its imports are) and returns Lean's exit
    code, the axioms of every theorem the source states, every declaration as Lean elaborates it, and the output."""
    space = f"{SPACE}.{module}"
    stated = re.findall(r"^(?:theorem|lemma) ([\w.]+)", source, re.M)
    copy = tmp_path / f"{module}Copy.lean"
    copy.write_text(source + "".join(f"\n#print axioms {space}.{n}" for n in stated) + print_statements(), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(copy)], cwd=ROOT / "lean", capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    found = {m[1]: set(re.split(r",\s*", m[2])) for m in
             re.finditer(rf"'{re.escape(space)}\.([\w.]+)' depends on axioms: \[([^\]]*)\]", out)}
    found |= {n: set() for n in re.findall(rf"'{re.escape(space)}\.([\w.]+)' does not depend on any axioms", out)}
    assert set(found) == set(stated) and len(stated) == len(set(stated)) > 0, out
    return r.returncode, found, re.findall(r"^STATED (.*)$", out, re.M), out


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_the_lean_module_compiles_with_standard_axioms_only(module: str, tmp_path: Path) -> None:
    rc, axioms, stated, out = read_by_lean(module, text_of(module), tmp_path)
    assert rc == 0 and ": warning" not in out, out
    assert {n: sorted(a - PIN.STANDARD) for n, a in axioms.items() if a - PIN.STANDARD} == {}, out
    pin = parts(ELABORATED_PIN)[module]
    assert stated == pin, {"new": [x for x in stated if x not in pin], "gone": [x for x in pin if x not in stated]}


@pytest.mark.lean_kernel
@needs_mathlib
def test_an_open_proof_is_caught(tmp_path: Path) -> None:
    """The proof that a sufficient set contains a smallest one replaced by `sorry`: Lean only warns and exits 0, so the axioms of
    everything that rests on it must tell."""
    src = text_of("Causation")
    head = "∃ M ⊆ T, MinSuff harm A M := by\n"
    start = src.index(head) + len(head)
    assert src.count(head) == 1
    rc, axioms, _, out = read_by_lean("Causation", src[:start] + "  sorry" + src[src.index("\n\n", start):], tmp_path)
    assert rc == 0, out
    assert {n for n, a in axioms.items() if "sorryAx" in a} == {
        "exists_minSuff", "harm_iff_branch", "butFor_iff", "ness_iff", "exists_ness", "tests_agree_iff"}, out


# one statement of each module weakened with its proof repaired, so that Lean accepts the module with the standard axioms
ACCEPTED = {
    "Challenge": ("complete_without_iff", [("τ ↔ ¬∃ c ∉ τ, ∀ q ∈ S, q ≠ q₀ → pass c q := by", "τ → ¬∃ c ∉ τ, ∀ q ∈ S, q ≠ q₀ → pass c q := Iff.mp <| by")]),
    "Evidence": ("respects_iff_update", [("    Respects A v ↔ ∀ e ∉ A, ∀ (r : E → X) (x : X), v (Function.update r e x) = v r := by",
                                          "    Respects A v → ∀ e ∉ A, ∀ (r : E → X) (x : X), v (Function.update r e x) = v r := Iff.mp <| by")]),
    "Custody": ("first_bad_link", [("∃ i < n, (∀ j ≤ i, vals j = head H (vals 0) ((List.range j).map recs)) ∧ vals (i + 1) ≠ H (vals i) (recs i) := by",
                                    "∃ i < n, vals (i + 1) ≠ H (vals i) (recs i) := by"),
                                   ("  refine ⟨i, hi, hj, fun he => hb ?_⟩", "  refine ⟨i, hi, fun he => hb ?_⟩")]),
    "Testimony": ("repair_iff", [("Consistent T (S \\ D) ↔ ∀ M ⊆ S, Conflict T M → ∃ i ∈ M, i ∈ D := by",
                                  "Consistent T (S \\ D) → ∀ M ⊆ S, Conflict T M → ∃ i ∈ M, i ∈ D := Iff.mp <| by")]),
    "Causation": ("tests_agree_iff", [("(∀ i, ButFor harm A i ↔ Ness harm A i) ↔ ∃! M, MinSuff harm A M := by",
                                       "(∀ i, ButFor harm A i ↔ Ness harm A i) → ∃! M, MinSuff harm A M := Iff.mp <| by")]),
    "Appeal": ("deference", [(": first c ∧ second c ↔ first c :=\n  ⟨And.left, fun f => ⟨f, h c f⟩⟩", ": first c ∧ second c → first c :=\n  let _ := h; And.left")]),
    "Burden": ("gate_is_burden", [(": isOk .cold o = true ↔ Met (leaves o) {true} := by", ": isOk .cold o = true → Met (leaves o) {true} := Iff.mp <| by")]),
}


@pytest.mark.lean_kernel
@needs_mathlib
@pytest.mark.parametrize("module", MODULES)
def test_a_weakened_statement_that_lean_accepts_is_caught(module: str, tmp_path: Path) -> None:
    """Only the pins tell."""
    name, pairs = ACCEPTED[module]
    src = swapped(module, *pairs)
    rc, axioms, stated, out = read_by_lean(module, src, tmp_path)
    assert rc == 0 and all(a <= PIN.STANDARD for a in axioms.values()), out
    gone = [x.split(" : ")[0] for x in parts(ELABORATED_PIN)[module] if x not in stated]
    assert gone == [f"{kind} {SPACE}.{module}.{name}" for kind in ("theorem", "explicit")], out
    assert names([x for x in parts(SOURCE_PIN)[module][:-1] if x not in source_lines(src)]) == [name]
