"""The feature audit audited: tools/audit/feature_audit.py run on tests/fixtures/audit/fake_repo, a fake repository
holding one planted instance of every gap rule and known totals (tests/fixtures/audit/expected.json).

* Every kind of GAP_KINDS is planted, and the gaps section lists exactly the expected (kind, item) pairs.
* Rule sabotage: each `f.gap(K_..., ...)` call disabled in turn, in a copy named *_sabotage_tmp: its planted
  items must disappear and the fixture check must fail.
* Counting rules: every section total equals the expected one; each counting expression sabotaged in a copy
  must make the totals check fail.
* Fault sources (v0.1.9 step 0b item 1): G5's value corruptions and the re-check scripts' built-in PLANTED faults
  are counted, and removing either source changes the totals.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))   # `tools.repo_map` and `tools.audit` for the audit module and its copies
from tools import sabotage_tmp as sbt  # noqa: E402

SCRIPT = ROOT / "tools" / "audit" / "feature_audit.py"
FIX = ROOT / "tests" / "fixtures" / "audit"
FAKE = FIX / "fake_repo"

EXPECTED: dict[str, Any] = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
EXPECTED_GAPS = sorted((str(g["kind"]), str(g["item"])) for g in EXPECTED["gap"])
EXPECTED_TOTALS = {str(k): str(v) for k, v in EXPECTED["totals"].items()}


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


AUDIT = load(SCRIPT, "feature_audit_under_test")
SOURCE = SCRIPT.read_text(encoding="utf-8")


def audit_of(mod: ModuleType) -> tuple[list[tuple[str, str]], dict[str, str], str]:
    """(gaps, section totals, Markdown) of the fake repository under `mod`."""
    sections, md = mod.build(FAKE)
    gap_table = sections[-1].blocks[-1]
    gaps = sorted((str(r[0]), str(r[1])) for r in gap_table.rows)
    return gaps, {s.title: s.total for s in sections}, md


def check_gaps(gaps: list[tuple[str, str]]) -> None:
    assert gaps == EXPECTED_GAPS, f"gaps differ from tests/fixtures/audit/expected.json:\n{gaps}"


def check_totals(totals: dict[str, str]) -> None:
    assert totals == EXPECTED_TOTALS, f"totals differ from tests/fixtures/audit/expected.json:\n{totals}"


@pytest.fixture(scope="module")
def real() -> tuple[list[tuple[str, str]], dict[str, str], str]:
    return audit_of(AUDIT)


def sabotaged(tmp_path: Path, old: str, new: str, tag: str) -> ModuleType:
    assert SOURCE.count(old) == 1, f"sabotage anchor must occur exactly once: {old!r} ({SOURCE.count(old)})"
    copy = tmp_path / f"feature_audit_{tag}_sabotage_tmp.py"
    copy.write_text(sbt.stub(SOURCE.replace(old, new), SCRIPT), encoding="utf-8")
    try:
        return load(copy, f"feature_audit_{tag}_sabotage_tmp")
    finally:
        copy.unlink()


# ------------------------------------------------------------------------------------------------ gap rules

def test_every_gap_kind_is_planted() -> None:
    planted = {k for k, _ in EXPECTED_GAPS}
    assert planted == set(AUDIT.GAP_KINDS), f"kinds without a planted instance: {set(AUDIT.GAP_KINDS) - planted}"


def test_each_kind_is_emitted_by_one_call() -> None:
    names = re.findall(r"^(K_[A-Z0-9_]+) = ", SOURCE, re.M)
    assert len(names) == len(AUDIT.GAP_KINDS)
    for n in names:
        assert SOURCE.count(f"f.gap({n},") == 1, n


def test_fixture_gaps(real: tuple[list[tuple[str, str]], dict[str, str], str]) -> None:
    check_gaps(real[0])


def test_unregistered_kind_is_refused() -> None:
    facts = AUDIT.Facts(root=FAKE, specs=[], py_rechecks={}, api_error="", lean=AUDIT.LeanIndex({}, {}, {}),
                        z3_ids=set(), z3_prefixes=set(), rust_ids=set(), faults_by_spec=AUDIT.Counter())
    with pytest.raises(ValueError, match="unregistered gap kind"):
        facts.gap("a kind nobody registered", "x")


KIND_CONSTS = re.findall(r"^(K_[A-Z0-9_]+) = ", SOURCE, re.M)


@pytest.mark.parametrize("const", KIND_CONSTS)
def test_rule_sabotage(const: str, tmp_path: Path) -> None:
    kind = getattr(AUDIT, const)
    mod = sabotaged(tmp_path, f"f.gap({const},", f"(lambda *_a: None)({const},", const.lower())
    gaps, _, _ = audit_of(mod)
    assert not [g for g in gaps if g[0] == kind], f"{const} still reported with its rule disabled"
    with pytest.raises(AssertionError):
        check_gaps(gaps)


# ------------------------------------------------------------------------------------------------ counting rules

def test_fixture_totals(real: tuple[list[tuple[str, str]], dict[str, str], str]) -> None:
    check_totals(real[1])


# (label, counting expression in feature_audit.py, sabotaged form)
COUNT_SABOTAGE = [
    ("spec count", "f\"{plural(len(f.specs), 'spec')} in {plural(len(fams)",
     "f\"{plural(len(f.specs) - 1, 'spec')} in {plural(len(fams)"),
    ("family count", 'fams[s["family"]] += 1', 'fams["one"] += 1'),
    ("lean theorems", 'if kind in ("theorem", "lemma"):', 'if kind in ("lemma",):'),
    ("gate cases", "        total += len(cases)\n        t.rows.append([gid,",
     "        total += len(cases[1:])\n        t.rows.append([gid,"),
    ("steps", 'steps = [as_dict(s) for s in as_list(data.get("step"))]',
     'steps = [as_dict(s) for s in as_list(data.get("step"))][1:]'),
    ("exit codes", "sorted(set(runner_codes) | {int(k) for k in bottom})",
     "sorted((set(runner_codes) | {int(k) for k in bottom}) - {5})"),
    ("api verbs", "frozenset\\(\\{([^}]*)\\}\\)', block)", "frozenzet\\(\\{([^}]*)\\}\\)', block)"),
    ("baseline PASS", "total += int(n)", "total += int(n) + 1"),
    ("tool files", 'p.suffix not in (".pyc",)', 'p.suffix not in (".pyc", ".json")'),
    ("G0 cases", "        total += len(cases)\n        t = Table([\"case\"",
     "        total += 0\n        t = Table([\"case\""),
    ("manifest faults", "total += len(mine)", "total += len(mine[1:])"),
    ("folder faults", "        total += len(names)\n        loose.rows", "        total += 0\n        loose.rows"),
    ("rust sabotage faults", "total += len(labels)", "total += 0"),
    ("G5 value source", "        else:\n            out.append(Fault(G5_SOURCE,",
     "        elif False:\n            out.append(Fault(G5_SOURCE,"),
    ("built-in fault source", "    out += builtin_planted(root)\n", "    out += []\n"),
    ("corpus certificates", "total += len(certs)", "total += len(certs[1:])"),
    ("attacks", 'for d in subdirs(root / "gates" / "fixtures" / "attacks"):',
     'for d in subdirs(root / "gates" / "fixtures" / "attacks")[1:]:'),
    ("tests collected", 'counts[ln.split("::", 1)[0]] += 1', 'counts[ln.split("::", 1)[0]] += 2'),
    ("failed collection left out", "for k, v in counts.items() if k not in failed}", "for k, v in counts.items()}"),
    ("count claims", "ct.rows.append([f\"`{e.get('id', '')}`\", \", \".join(ss)])", "pass"),
    ("measured specs", "measured_specs += 1", "measured_specs += 2"),
    ("stated limit", "limited = [m for m in unmutated if m in declared]", "limited = list[str]()"),
    ("undeclared spec module", "for m in unmutated if m not in declared]", "for m in unmutated if False]"),
    ("conditions", "nc = sum(len(v) for v in decl.values())", "nc = len(decl)"),
    ("gap total", "f\"{plural(len(f.gaps), 'gap')} of", "f\"{plural(len(f.gaps) + 1, 'gap')} of"),
    ("G5 structural source", "total += len(g5s)", "total += 0"),
    ("implied conditions", "implied += 1", "implied += 2"),
    ("out-of-scope tags", "oos = sum(1 for t in tags if t.out_of_scope)", "oos = 0"),
    # the two exemptions: removed, they turn a valid fixture entry into a gap (the gap total changes)
    ("implied exemption", "if c.implied_by:        #", "if False:        #"),
    ("out-of-scope acceptance", "        if t.out_of_scope:\n            continue\n", ""),
    ("library families", "{plural(len(fams.rows), 'library family', 'library families')}.",
     "{plural(len(fams.rows[1:]), 'library family', 'library families')}."),
    # a rule that no G0 case plants, no longer noticed (the gap total changes)
    ("library family rule without a case", "elif rule not in refused:", "elif False:"),
    ("library family with a blank reason", "if not isinstance(reason, str) or not any(map(str.isalnum, reason)):", "if False:"),
    ("library family with a rule and a reason", '            if "scope_rule" in e:\n', "            if False:\n"),
]


@pytest.mark.parametrize("label,old,new", COUNT_SABOTAGE, ids=[c[0] for c in COUNT_SABOTAGE])
def test_count_sabotage(label: str, old: str, new: str, tmp_path: Path) -> None:
    mod = sabotaged(tmp_path, old, new, re.sub(r"\W+", "_", label))
    _, totals, _ = audit_of(mod)
    with pytest.raises(AssertionError):
        check_totals(totals)


def test_the_stated_limit_is_named_in_the_text(real: tuple[list[tuple[str, str]], dict[str, str], str]) -> None:
    assert ("Stated limit, not closed: 1 family spec module not mutated by any run: `custodes_cert.fake_limited`. "
            "Fixture reason.") in real[2]


def test_the_real_limit_is_the_six_family_spec_modules() -> None:
    """The declared list equals what the sources and the recorded scores say, so it cannot go stale."""
    scores = json.loads((ROOT / "tools" / "audit" / "mutation_scores.json").read_text(encoding="utf-8"))["modules"]
    declared = AUDIT.load_toml(ROOT / "tools" / "audit" / "checker_modules.toml")["limit"]["modules"]
    assert len(declared) == 6
    assert declared == [m for m in AUDIT.spec_modules(ROOT) if m not in scores]


# ------------------------------------------------------------------------------------------------ a reason in place of a rule

def test_a_stated_reason_is_shown_in_place_of_the_rule(real: tuple[list[tuple[str, str]], dict[str, str], str]) -> None:
    row = next(ln for ln in real[2].splitlines() if ln.startswith("| `reasoned` |"))
    assert row.rstrip(" |").endswith("| none (reason stated)"), row
    assert not [g for g in real[0] if "`reasoned`" in g[1]]


def answered(answer: object, *_args: object) -> object:
    return answer


@pytest.mark.parametrize("keys", [
    {}, {"scope_rule": "fake-rule"}, {"scope_rule": "no-such-rule"}, {"scope_rule": ""}, {"scope_rule": 5},
    *({"no_scope_rule": x} for x in ("a reason", " a", "", "  ", "\u200b", "\u00a0", "...", "\u00e9", "5", 5, 0, True, False, 1.5, [], ["a reason"], {"a": "b"})),
    *({"no_scope_rule": x, "scope_rule": y} for x in ("a reason", " ", 5) for y in ("fake-rule", "no-such-rule", "")),
], ids=repr)
def test_the_audit_and_the_gate_judge_a_declaration_alike(keys: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two implementations of one condition, neither of which imports the other: over odd values they say the same."""
    from custodes_cert import scope_rules
    from gates import famscope_check
    from gates.common import Report
    monkeypatch.setattr(scope_rules, "RULES", {"fake-rule": "image_dynamics_violations"})
    fam = {"id": "planted", "module": "lean/Fake/Basic.lean", "theorems": ["good_sound"], "recheck": "python/check_fa.py", "claims": "c", "limits": ["l"]}
    holder = {**fam, "id": "holder", "scope_rule": "fake-rule"}      # so that the rule always has a family
    rep = Report("FAMSCOPE")
    famscope_check.check_library_families({"library_family": [holder, {**fam, **keys}]}, FAKE, rep)
    answers: dict[str, object] = {"load_toml": {"library_family": [holder, {**fam, **keys}]}, "gate_rows": [{"fixtures": "x"}],
                                  "subdirs": [tmp_path], "expect_of": ("fail", "fake-rule: planted")}
    for name, answer in answers.items():
        monkeypatch.setattr(AUDIT, name, partial(answered, answer))
    facts = AUDIT.Facts(root=FAKE, specs=[], py_rechecks={}, api_error="", z3_ids=set(), z3_prefixes=set(), rust_ids=set(),
                        lean=AUDIT.LeanIndex({}, {}, decls={"good_sound": {"Fake.Basic"}}), faults_by_spec=AUDIT.Counter())
    facts.faults += [AUDIT.Fault("python/check_fa.py", "x", "Q.good", "mismatch", "planted", "builtin")]
    AUDIT.library_families(facts)
    assert (len(rep.findings) > 0) == (len(facts.gaps) > 0), (keys, rep.findings, facts.gaps)
    assert not [x for x in rep.findings + [g[1] for g in facts.gaps] if "holder" in x], (rep.findings, facts.gaps)
    good = keys == {"scope_rule": "fake-rule"} or (list(keys) == ["no_scope_rule"] and keys["no_scope_rule"] in ("a reason", " a", "\u00e9", "5"))
    assert (rep.findings == []) == good, (keys, rep.findings)


# ------------------------------------------------------------------------------------------------ fault sources

def test_g5_and_builtin_faults_are_counted(real: tuple[list[tuple[str, str]], dict[str, str], str]) -> None:
    md = real[2]
    assert "| `ex1/result:x` | Q.good | kernel REJECT (G5) |" in md
    assert "| `python/check_fa.py` | `c1/bump` | Q.good | mismatch |" in md
    row = next(ln for ln in md.splitlines() if ln.startswith("| `Q.good` |"))
    assert row.rstrip(" |").endswith("| 3"), row      # one manifest fault, one G5 corruption, one built-in fault
