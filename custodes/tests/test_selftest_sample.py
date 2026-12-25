"""The papers' self-test runs in full only when its inputs change; otherwise it samples, logs and trends.

Owner, 18 December 2026: "Self-test doesn't need to run every time. We already have checked it. Unless the test
changes, no need to rerun, just sample and log and use trending."

Covered here, without Lean: the input key changes when any listed input changes; a changed key gives a full run
and the same key a sampled one (through the signed full-run record, with a throwaway key); every sampled run
covers every layer; the rotation covers every item within the stated number of runs; the trend flags a flip;
a sampled run is reported PASS or FAIL by the runner, never REUSED or SKIP. Each property has a sabotage that
must make its check fail: a key that omits the self-test code, a sampler that drops a layer, a trend that hides
a flip."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import passledger, runner, stepdecide  # noqa: E402
from tools import selftest_advanced as sa  # noqa: E402
from tools import selftest_sample as ss  # noqa: E402

MANIFEST: dict[str, Any] = sa.toml_loads((REPO / "docs" / "explainer" / "claims.toml").read_text(encoding="utf-8"))

SOURCE = REPO / "tools" / "selftest_sample.py"
ENV: dict[str, object] = {"python": {"version": "3.14.0t", "distributions": ["sympy==1.14.0"]},
                          "cadabra": {"cadabra2": "exit 0: 2.4.5"},
                          "lean_binaries": {"custodes:nanoda_bin": "ab" * 32}}


def sabotaged(tmp: Path, find: str, replace: str) -> ModuleType:
    """tools/selftest_sample.py with one edit, loaded from a copy outside the checkout."""
    src = SOURCE.read_text(encoding="utf-8")
    assert src.count(find) == 1, f"sabotage site occurs {src.count(find)} times: {find!r}"
    d = tmp / "sabotage" / "tools"
    d.mkdir(parents=True)
    f = d / "selftest_sample_copy.py"
    f.write_text(src.replace(find, replace), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("selftest_sample_copy", f)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["selftest_sample_copy"] = mod   # dataclasses look their module up by name
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------- 1. input key

# Every input the brief names, as a file in a planted checkout: the self-test code, its claim and fault manifest
# and the paper, a check script and the package it imports, the gates and G3's binary pins, the planted G2 case,
# the targets and a target's Lean sources, lake manifest and toolchain, the Cadabra confirmation and its pin,
# the signer list and the Python lock file. The list is the test's own, not the module's, so a module that
# forgets an input cannot also forget to test it.
REQUIRED_FILES: tuple[str, ...] = (
    "tools/selftest_advanced.py",
    "tools/selftest_sample.py",
    "docs/explainer/claims.toml",
    "docs/explainer/gluing_obstructions.tex",
    "python/check_gluing.py",
    "tools/fixtures/g2_fail_partial/target.toml",
    "targets/custodes.toml",
    "lean/lake-manifest.json",
    "lean/lean-toolchain",
    "cadabra/run.sh",
    "tools/requirements-lock.txt",
)
# Not inputs: build output, caches, reports, and the code under test (owner, 18 and 19 December 2026: "Unless the
# test changes, no need to rerun"). A change to these must not force a full run.
NOT_INPUTS: tuple[str, ...] = ("lean/.lake/build/x.olean", "python/__pycache__/x.pyc",
                               "custodiet-selftest-advanced-report.md", "docs/plans/NOTES.md",
                               "run_gates.py", "python/custodes_cert/passledger.py", "gates/g3_replay.py",
                               "gates/replay/binaries.toml", "gates/fixtures/g1/fail_sorry/Main.lean",
                               "lean/Custodes/Basic.lean", "keys/allowed_signers")


def planted_checkout(root: Path) -> Path:
    for rel in REQUIRED_FILES + NOT_INPUTS:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"{rel}\n", encoding="utf-8")
    (root / "targets" / "custodes.toml").write_text('root = ".."\n[lean]\nproject = "lean"\n', encoding="utf-8")
    return root


def key_problems(mod: ModuleType, root: Path) -> list[str]:
    """Inputs whose change leaves the key unchanged, and non-inputs whose change moves it."""
    key: Callable[[], str] = lambda: mod.key_of(mod.key_inputs(root, ENV))  # noqa: E731
    k0 = key()
    problems: list[str] = []
    for rel in REQUIRED_FILES:
        p = root / rel
        old = p.read_bytes()
        p.write_bytes(old + b"# changed\n")
        if key() == k0:
            problems.append(f"changing {rel} left the key unchanged")
        p.unlink()
        if key() == k0:
            problems.append(f"removing {rel} left the key unchanged")
        p.write_bytes(old)
    for name in ENV:
        if mod.key_of(mod.key_inputs(root, {**ENV, name: {"changed": True}})) == k0:
            problems.append(f"changing the environment entry {name} left the key unchanged")
    more = {**ENV, "python": {**ENV["python"], "distributions": ["sympy==1.14.0", "numpy==9.9"]}}  # type: ignore[dict-item]
    if mod.key_of(mod.key_inputs(root, more)) != k0:
        problems.append("changing the installed distributions (not an input; the lock file is) moved the key")
    for rel in NOT_INPUTS:
        p = root / rel
        p.write_text("changed\n", encoding="utf-8")
        if key() != k0:
            problems.append(f"changing {rel} (not an input) moved the key")
    return problems


def test_key_changes_when_any_listed_input_changes(tmp_path: Path) -> None:
    root = planted_checkout(tmp_path / "c")
    assert key_problems(ss, root) == []
    k = ss.key_of(ss.key_inputs(root, ENV))
    assert len(k) == 64 and k == ss.key_of(ss.key_inputs(root, ENV))   # deterministic


def test_target_projects_come_from_the_targets() -> None:
    projects = ss.target_projects(REPO)
    assert set(projects) == {"custodes", "physcheck", "liorhybrid"}
    assert projects["custodes"] == (REPO / "lean").resolve()
    assert projects["liorhybrid"] == (REPO.parent / "canonicalization" / "lean").resolve()


def test_sabotage_key_omits_the_selftest_code(tmp_path: Path) -> None:
    bad = sabotaged(tmp_path, '    "tools/selftest_advanced.py",      # the self-test\n', "")
    root = planted_checkout(tmp_path / "c")
    problems = key_problems(bad, root)
    assert any("tools/selftest_advanced.py" in p for p in problems), problems


def test_sabotage_key_takes_the_code_under_test(tmp_path: Path) -> None:
    """Sabotage: a key over the gates (code under test) forces a full run on every gate change; the check catches it."""
    bad = sabotaged(tmp_path, '    "targets",                         # the targets the self-test names\n',
                    '    "targets",\n    "gates",\n')
    root = planted_checkout(tmp_path / "c")
    problems = key_problems(bad, root)
    assert any("gates/g3_replay.py" in p for p in problems), problems


def test_sabotage_key_takes_the_package_under_test(tmp_path: Path) -> None:
    bad = sabotaged(tmp_path, 'INPUT_TREE_SKIP: dict[str, frozenset[str]] = {"python": frozenset({"custodes_cert"})}',
                    'INPUT_TREE_SKIP: dict[str, frozenset[str]] = {}')
    root = planted_checkout(tmp_path / "c")
    problems = key_problems(bad, root)
    assert any("python/custodes_cert/passledger.py" in p for p in problems), problems


# ------------------------------------------------------------------------------------- 2. full or sampled

def enable_signing(tmp: Path, root: Path, mp: pytest.MonkeyPatch) -> None:
    """A throwaway key outside the checkout, allowed the pass-ledger namespace; the ledger outside it too."""
    key = tmp / "throwaway_battery"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "t", "-f", str(key)], check=True,
                   stdin=subprocess.DEVNULL)
    pub = " ".join(key.with_name(key.name + ".pub").read_text().split()[:2])
    (root / "keys").mkdir(parents=True, exist_ok=True)
    (root / "keys" / "allowed_signers").write_text(f'battery@test namespaces="custodes.passledger/1" {pub}\n')
    mp.setenv("CUSTODES_SIGNING_KEY", str(key))
    mp.setenv("CUSTODES_PASS_LEDGER", str(tmp / "ledger"))
    mp.setenv("CUSTODES_SELFTEST_TREND", str(tmp / "trend.jsonl"))
    mp.delenv("CUSTODES_COLD", raising=False)


def test_changed_key_gives_full_same_key_gives_sampled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = planted_checkout(tmp_path / "c")
    enable_signing(tmp_path, root, monkeypatch)
    inputs = ss.key_inputs(root, ENV)
    first = ss.choose_mode(root, inputs, [])
    assert first.mode == "full" and "no full run recorded" in first.reason
    p, why = ss.record_full_run(root, inputs, "FAIL", {"claims": 40, "faults": 61})
    assert p is not None, why
    assert ss.choose_mode(root, inputs, []).mode == "sampled"
    assert ss.choose_mode(root, inputs, [], full=True).mode == "full"
    # the record is record-only: the pass ledger never offers it as a reusable verdict
    assert not passledger.lookup(root, ss.FULL_STEP, inputs).reusable
    # the key changes with the self-test code: full again
    (root / "tools" / "selftest_advanced.py").write_text("# changed\n", encoding="utf-8")
    changed = ss.key_inputs(root, ENV)
    assert ss.choose_mode(root, changed, []).mode == "full"
    # a tampered record is no record
    (root / "tools" / "selftest_advanced.py").write_text("tools/selftest_advanced.py\n", encoding="utf-8")
    assert ss.choose_mode(root, inputs, []).mode == "sampled"
    p.write_text(p.read_text().replace('"FAIL"', '"PASS"'), encoding="utf-8")
    m = ss.choose_mode(root, inputs, [])
    assert m.mode == "full" and "signature" in m.reason


def test_unfinished_run_is_never_recorded_as_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = planted_checkout(tmp_path / "c")
    enable_signing(tmp_path, root, monkeypatch)
    inputs = ss.key_inputs(root, ENV)
    for verdict in ("ERROR", "TIMEOUT"):
        p, why = ss.record_full_run(root, inputs, verdict, {})
        assert p is None and "not a finished full run" in why
    assert ss.choose_mode(root, inputs, []).mode == "full"


# ------------------------------------------------------------------------------------------- 3. the sample

def real_universe() -> dict[str, list[str]]:
    return sa.item_universe(REPO, MANIFEST)


def layer_problems(mod: ModuleType, universe: Mapping[str, Sequence[str]], runs: int) -> list[str]:
    """Sampled runs that miss a layer, or run more than one target."""
    problems: list[str] = []
    seed = mod.sample_seed("0" * 64)
    for c in range(runs):
        got: dict[str, list[str]] = mod.sample(universe, seed, c)
        layers = {mod.STRATUM_LAYER[s] for s, items in got.items() if items}
        missing = set(mod.LAYERS) - layers
        if missing:
            problems.append(f"run {c}: layer(s) {sorted(missing)} not sampled")
        if len(got.get(mod.TARGETS, [])) > 1:
            problems.append(f"run {c}: {len(got[mod.TARGETS])} targets in one run")
    return problems


def test_universe_is_the_full_runs_items() -> None:
    u = real_universe()
    assert ss.check_universe(u) == []
    assert len(u["claims"]) + len(u[ss.TARGETS]) == 40
    assert sum(len(u[s]) for s in ("script", "code", "kernel", "paper", "gate")) == 61
    assert {s: len(u[s]) for s in ss.STRATA} == {"claims": 37, ss.TARGETS: 3, "script": 13, "code": 7, "kernel": 12,
                                                 "paper": 3, "gate": 26}


def test_version_claim_ids_are_what_version_claims_produces(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_tool(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None,
                timeout: float = 3600) -> tuple[int, str, float]:
        return 1, "", 0.0
    monkeypatch.setattr(sa, "sh", no_tool)
    tex = (REPO / str(MANIFEST["paper"])).read_text(encoding="utf-8")
    assert [c["id"] for c in sa.version_claims(REPO, tex)] == list(sa.VERSION_CLAIM_IDS)
    assert [c["id"] for c in sa.gate_findings(REPO, tex)] == list(sa.GATE_FINDING_IDS)


def test_every_sampled_run_covers_every_layer() -> None:
    u = real_universe()
    assert layer_problems(ss, u, 3 * ss.runs_to_cover(u)) == []


def test_sabotage_sampler_drops_a_layer(tmp_path: Path) -> None:
    bad = sabotaged(tmp_path, "sizes[s], counter) for s in STRATA}", 'sizes[s], counter) for s in STRATA if s != "kernel"}')
    problems = layer_problems(bad, real_universe(), 2)
    assert problems and all("kernel" in p for p in problems), problems


def test_rotation_covers_every_item_within_the_stated_runs() -> None:
    u = real_universe()
    runs = ss.runs_to_cover(u)
    assert runs == 6        # the bound the brief asks to state (SIZES against the v0.1.8.2 manifest)
    every = {i for s in ss.STRATA for i in u[s]}
    for key in ("0" * 64, "f" * 64, "3a" * 32):
        seed = ss.sample_seed(key)
        for start in (0, 5, 17):    # any R consecutive runs, not only the first R
            seen = {i for c in range(start, start + runs) for items in ss.sample(u, seed, c).values() for i in items}
            assert seen == every, sorted(every - seen)[:5]
        # one run fewer does not always suffice: the bound is tight for the largest stratum
        short = {i for c in range(runs - 1) for items in ss.sample(u, seed, c).values() for i in items}
        assert short != every


def test_order_is_fixed_by_the_key_and_no_local_random_generator() -> None:
    u = real_universe()
    a, b = ss.sample(u, ss.sample_seed("1" * 64), 0), ss.sample(u, ss.sample_seed("1" * 64), 0)
    assert a == b
    assert ss.sample(u, ss.sample_seed("2" * 64), 0) != a
    assert ss.sample_seed("1" * 64, b"beacon") != ss.sample_seed("1" * 64)   # where the beacon plugs in
    assert ss.SEED_DOMAIN == "custodes.selftest.sample-seed/1"
    src = SOURCE.read_text(encoding="utf-8")
    for banned in ("import random", "from random", "import secrets", "from secrets", "os.urandom", "uuid4"):
        assert banned not in src


def test_scripts_needed_follow_totals_and_paper_faults() -> None:
    need = sa.scripts_needed(MANIFEST, {"total:row_projective"}, {"paper_count_changed", "data_goodness"})
    assert {"check_projplanes", "check_hp2_sparse", "check_hurwitz", "check_gluing"} <= need
    goodness = next(m for m in MANIFEST["mutant"] if m["id"] == "data_goodness")
    assert goodness["run"] in need


# ------------------------------------------------------------------------------------------- 4. the trend

def rec(key: str, mode: str, items: Sequence[tuple[str, str]], n: int) -> dict[str, object]:
    return {"schema": ss.TREND_SCHEMA, "key": key, "mode": mode, "time": f"2026-12-18T00:{n:02d}:00+00:00",
            "items": [{"id": i, "layer": "claims", "outcome": o, "secs": 1.0} for i, o in items]}


def flip_problems(mod: ModuleType) -> list[str]:
    """A held-to-failed change under one key after nine held runs must be flagged as a defect signal, in the
    flips and in the report section; a change that came with a new key is flagged but is not a defect."""
    k1, k2 = "1" * 64, "2" * 64
    log = [rec(k1, "sampled", [("count:x", "held"), ("count:y", "held")], n) for n in range(9)]
    log.append(rec(k1, "sampled", [("count:x", "failed"), ("count:y", "held")], 9))
    problems: list[str] = []
    fl = mod.flips(log)
    if not any(f.id == "count:x" and f.defect for f in fl):
        problems.append(f"held -> failed under the same key not flagged as a defect: {fl}")
    if any(f.id == "count:y" for f in fl):
        problems.append("an unchanged item was flagged")
    section = mod.trend_section(log, k1, {"count:x": "claims", "count:y": "claims"})
    head = section.split("### Coverage")[0]
    if "DEFECT SIGNAL | count:x" not in head:
        problems.append("the report section does not flag count:x before the coverage")
    log2 = [*log, rec(k2, "full", [("count:x", "held"), ("count:y", "held")], 10)]
    fl2 = mod.flips(log2)
    if not any(f.id == "count:x" and not f.defect and not f.same_key for f in fl2):
        problems.append(f"failed -> held with a new key not listed as changed: {fl2}")
    return problems


def test_trend_flags_a_flip() -> None:
    assert flip_problems(ss) == []


def test_sabotage_trend_hides_a_flip(tmp_path: Path) -> None:
    bad = sabotaged(tmp_path, "return sorted(out, key=lambda f: (not f.defect, f.layer, f.id))",
                    "return sorted([f for f in out if not f.defect], key=lambda f: (f.layer, f.id))")
    assert flip_problems(bad) != []


def test_trend_coverage_and_runs_since(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_SELFTEST_TREND", str(tmp_path / "t" / "trend.jsonl"))
    path = ss.trend_path(tmp_path / "checkout")
    k = "1" * 64
    ss.append_trend(path, rec(k, "sampled", [("a", "held")], 0))
    ss.append_trend(path, rec(k, "sampled", [("b", "caught")], 1))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("not json\n")              # an unreadable line is skipped, never repaired
    log = ss.read_trend(path)
    assert len(log) == 2 and len(path.read_text().splitlines()) == 3
    assert ss.coverage(log, k, ["a", "b", "c"]) == (2, 2, 3)
    s = ss.trend_section(log, k, {"a": "claims", "b": "gate", "c": "kernel"})
    assert "2 of 3 items exercised at least once under this key" in s
    assert "| a | claims | held | 1 |" in s and "| c | kernel | - | never |" in s


def test_trend_log_is_refused_inside_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_SELFTEST_TREND", str(tmp_path / "trend.jsonl"))
    with pytest.raises(ValueError, match="inside the checkout"):
        ss.trend_path(tmp_path)


# ------------------------------------------------------------- 5. end to end, with the heavy parts replaced

def fake_checkout(tmp: Path) -> Path:
    """A checkout the self-test can start in: the real manifest, paper, gates and scripts (linked), empty build
    folders, and its own keys."""
    root = tmp / "co"
    for d in ("python", "gates", "targets", "tools"):
        (root / d).parent.mkdir(parents=True, exist_ok=True)
        (root / d).symlink_to(REPO / d)
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "explainer").symlink_to(REPO / "docs" / "explainer")
    for d in ("lean/.lake/build", "physcheck/.lake/build"):
        (root / d).mkdir(parents=True)
    return root


def heavy_parts_replaced(mp: pytest.MonkeyPatch, calls: list[str]) -> None:
    def script(root: Path, name: str, troot: Path | None = None, timeout: float = 1800) -> sa.ScriptResult:
        calls.append(f"script:{name}")
        return {"rc": 0, "pass": 7, "fail": 0, "secs": 0.1, "tail": "PASS=7 FAIL=0"}

    def gates(run: Callable[[str], sa.GateRun], lanes: tuple[tuple[str, ...], ...] = sa.GATE_LANES
              ) -> dict[str, sa.GateRun]:
        out: dict[str, sa.GateRun] = {}
        for lane in lanes:
            for t in lane:
                calls.append(f"target:{t}")
                # G3's verdict from the pass ledger, as the real run_gates prints it: inside the self-test's
                # captured output only, never on its own stdout
                out[t] = (0, f"REUSED G3: 1 unit(s) from signed reuse receipts, not run: g3:{t} (pass ledger)\n"
                             f"PASS    G0 (gates on gates)  1.0s\nREUSED  G3 on {t}  0.2s\n", 1.0)
        return out

    def mutant(kind: str) -> Callable[..., sa.Mutant]:
        def run(root: Path, m: Mapping[str, object], *rest: object) -> sa.Mutant:
            calls.append(f"{kind}:{m['id']}")
            layer = str(m.get("layer", kind))
            return {"id": str(m["id"]), "layer": "paper" if layer == "paper_g4" else layer, "caught": True,
                    "why": "planted", "secs": 0.1}
        return run

    def plan(root: Path, tgt: str, cold: bool) -> str:
        return "taken from the pass ledger (test)"

    def versions(root: Path, tex: str) -> list[sa.Claim]:
        return [{"kind": "version", "id": i, "stated": "x", "got": "x", "ok": True, "why": ""}
                for i in sa.VERSION_CLAIM_IDS]

    def partial(root: Path) -> sa.Mutant:
        return {"id": sa.PARTIAL_ID, "layer": "gate", "caught": True, "why": "planted", "secs": 0.1}

    def which(name: str) -> str:
        return "/usr/bin/" + name

    mp.setattr(sa, "run_script", script)
    mp.setattr(sa, "gates_on_targets", gates)
    mp.setattr(sa, "g3_ledger_plan", plan)
    mp.setattr(sa, "version_claims", versions)
    mp.setattr(sa, "b_script", mutant("script"))
    mp.setattr(sa, "b_kernel", mutant("kernel"))
    mp.setattr(sa, "b_paper_g4", mutant("paper_g4"))
    mp.setattr(sa, "b_gate", mutant("gate"))
    mp.setattr(sa, "b_case_partial", partial)
    mp.setattr(shutil, "which", which)
    mp.setattr(ss, "environment", fixed_env(ENV))


def fixed_env(env: dict[str, object]) -> Callable[[Path], dict[str, object]]:
    def environment(root: Path) -> dict[str, object]:
        return env
    return environment


def run_selftest(root: Path, out: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, list[str]]:
    code = sa.main(["--root", str(root), "--out", str(out), "--jobs", "2", *args])
    return code, capsys.readouterr().out.splitlines()


def runner_status(code: int, lines: list[str]) -> str:
    """The verdict of its step, which is record-only and no tool step."""
    reused = runner._reused_line(runner._Exec(code, lines, None, True)) is not None  # pyright: ignore[reportPrivateUsage]
    program = stepdecide.Program(stepdecide.own_program())
    return program.ask([stepdecide.Step(True, "ran", False, stepdecide.exit_word(code), reused, tool=False)])[0]


def test_end_to_end_full_then_sampled_never_reused_or_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    root = fake_checkout(tmp_path)
    enable_signing(tmp_path, root, monkeypatch)
    calls: list[str] = []
    heavy_parts_replaced(monkeypatch, calls)

    # 1. no full run recorded under this key: full, and recorded
    code, out = run_selftest(root, tmp_path / "o1", capsys)
    assert any(l.startswith("  mode: full (no full run recorded") for l in out), out[:5]
    assert sum(c.startswith("target:") for c in calls) == 3
    assert any(l.startswith("  full-run record: selftest_advanced_full-run-") for l in out), out
    full_status = runner_status(code, out)

    # 2. same key: sampled, a real run of every layer, at most one target, its own verdict
    for n in range(2):
        calls.clear()
        code, out = run_selftest(root, tmp_path / f"o{n + 2}", capsys)
        assert any(l.startswith("  mode: sampled (full run recorded under key") for l in out), out[:5]
        last = [l for l in out if l.startswith("ADVANCED SELFTEST SAMPLED ")]
        assert last and "Sampled " in last[0] and " claims, " in last[0] and " faults (rotation run " in last[0]
        assert f"rotation run {n + 1} under this key" in last[0]
        assert sum(c.startswith("target:") for c in calls) == 1
        assert {c.split(":")[0] for c in calls} >= {"script", "target", "kernel", "gate"}
        assert code in (0, 1)
        st = runner_status(code, out)
        assert st in ("PASS", "FAIL") and st not in runner.RECORD_NOT_RUN, (st, out)
        assert not any(l.startswith("REUSED G") for l in out)
        res = json.loads((tmp_path / f"o{n + 2}" / "custodiet-selftest-advanced-results.json").read_text())
        assert res["mode"] == "sampled" and res["sampled"].startswith("sampled ")
        rep = (tmp_path / f"o{n + 2}" / "custodiet-selftest-advanced-report.md").read_text()
        assert "## Trend" in rep and "### Coverage of the current key" in rep
    assert full_status in ("PASS", "FAIL")

    # 3. the trend log holds one record per run, each item with its outcome and duration
    log = ss.read_trend(tmp_path / "trend.jsonl")
    assert [r["mode"] for r in log] == ["full", "sampled", "sampled"]
    assert len(ss._items(log[0])) == 101   # pyright: ignore[reportPrivateUsage]
    assert all({"id", "layer", "outcome", "secs"} <= set(i) for r in log for i in ss._items(r))  # pyright: ignore[reportPrivateUsage]

    # 4. the key changes (the environment): full again
    monkeypatch.setattr(ss, "environment", fixed_env({**ENV, "python": {"version": "changed"}}))
    calls.clear()
    code, out = run_selftest(root, tmp_path / "o9", capsys)
    assert any(l.startswith("  mode: full (no full run recorded") for l in out), out[:5]
    assert sum(c.startswith("target:") for c in calls) == 3


def test_forced_sample_without_record_is_a_real_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    root = fake_checkout(tmp_path)
    enable_signing(tmp_path, root, monkeypatch)
    calls: list[str] = []
    heavy_parts_replaced(monkeypatch, calls)
    code, out = run_selftest(root, tmp_path / "o", capsys, "--sample")
    assert any(l.startswith("  mode: sampled (--sample (forced") for l in out)
    assert runner_status(code, out) in ("PASS", "FAIL")
    assert not any(l.startswith("  full-run record: selftest") for l in out)   # a sample never records a full run
    assert ss.choose_mode(root, ss.key_inputs(root), []).mode == "full"


def test_durations_ignore_the_wall_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    """The run's time and each claim's, with a wall clock set forward by an hour at every reading (v0.1.9 step K6)."""
    root = fake_checkout(tmp_path)
    enable_signing(tmp_path, root, monkeypatch)
    heavy_parts_replaced(monkeypatch, [])
    readings = [1.7e9]

    def wall() -> float:
        readings.append(readings[-1] + 3600)
        return readings[-1]
    monkeypatch.setattr(sa, "time", SimpleNamespace(time=wall, monotonic=time.monotonic))
    code, _ = run_selftest(root, tmp_path / "o", capsys)
    assert code in (0, 1)
    res = json.loads((tmp_path / "o" / "custodiet-selftest-advanced-results.json").read_text(encoding="utf-8"))
    assert 0 < res["secs"] < 600
    items = {str(i["id"]): i for i in ss._items(ss.read_trend(tmp_path / "trend.jsonl")[0])}  # pyright: ignore[reportPrivateUsage]
    timed = [items[f"version:{i}"]["secs"] for i in sa.VERSION_CLAIM_IDS]
    assert timed and all(isinstance(s, (int, float)) and 0 <= s < 600 for s in timed), timed
