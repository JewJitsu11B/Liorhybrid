"""The declaration ledger (custodes.declledger/1): hash chain, one signed head, checkpoints against rollback and
forks, certificate-file binding, revocation with propagation, dependency order, the policy fingerprint, and G3
end to end on a copy of gates/fixtures/g3/pass_decide: a cold run fills the ledger, an unchanged run does no
compile, export or kernel work, and a one-line change re-checks only what changed.

Keys are throwaway keys made in pytest's temporary folder."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import ALLOWED_AXIOMS, ELAN_BIN, Report  # noqa: E402
from custodes_cert import declcert, declledger as dl, sign  # noqa: E402
from tests.conftest import keep_g3  # noqa: E402

needs_lean = pytest.mark.skipif(not (Path(ELAN_BIN) / "lake").exists(), reason="no Lean toolchain (elan)")
needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
TC = "leanprover/lean4:v4.35.0"
PINS = {"lean": "1" * 64, "leanchecker": "2" * 64, "nanoda_bin": "3" * 64}
F = declcert.Facts


def keygen(d: Path, label: str) -> tuple[Path, str]:
    d.mkdir(parents=True, exist_ok=True)
    key = d / label
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", label, "-f", str(key)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)
    return key, key.with_suffix(".pub").read_text(encoding="utf-8").strip()


class Env:
    """A checkout stand-in (keys/allowed_signers), an Alexandria store with a ledger folder, a pin path."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.key, pub = keygen(tmp / "k", "good")
        self.foreign, _ = keygen(tmp / "k", "foreign")
        self.root = tmp / "co"
        (self.root / "keys").mkdir(parents=True)
        (self.root / "keys" / "allowed_signers").write_text(
            f'dc@test namespaces="custodes.declcert/1" {pub}\n', encoding="utf-8")
        self.alex = tmp / "alex"
        self.store = self.alex / "ledger"
        monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(self.alex))
        monkeypatch.setenv(dl.PIN_ENV, str(tmp / "pin" / "ledger.pin"))

    def bundle(self, name: str, text: str = "x") -> dict[str, object]:
        p = self.alex / "decls" / f"{name}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return {"op": "batch", "file": f"decls/{name}.jsonl", "cert": dl.sha256_file(p)}

    def append(self, entries: list[dict[str, object]], key: Path | None = None) -> dl.Head | None:
        return dl.append(self.store, self.root, self.root, entries, key or self.key)

    def open(self) -> dl.Ledger:
        return dl.open_ledger(self.store, self.root, dl.checkpoints(self.store, self.root))


def closure() -> dict[declcert.Name, declcert.Facts]:
    return {
        ("f",): F("def", "a1", "b1", frozenset({("f",)}), frozenset()),
        ("g",): F("thm", "a2", "b2", frozenset({("g",)}), frozenset({("f",)})),
        ("h",): F("thm", "a3", "b3", frozenset({("h",)}), frozenset()),
    }


def deps(facts: dict[declcert.Name, declcert.Facts], policy: str = "p") -> tuple[dict[declcert.Name, str],
                                                                                    dict[str, set[str]]]:
    keys = declcert.compute_keys(facts, TC, PINS, policy)
    return keys, g3.node_deps_of(facts, keys)


def cert_rows(keys: Iterable[str]) -> list[dict[str, object]]:
    return [{"op": "cert", "key": k, "b": "last"} for k in dict.fromkeys(keys)]


def certify_all(env: Env, keys: dict[declcert.Name, str], name: str = "b1") -> None:
    env.append([env.bundle(name), *cert_rows(keys.values())])


@needs_ssh
def test_append_open_and_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch)
    keys, nd = deps(closure())
    certify_all(env, keys)
    lg = env.open()
    assert lg.head.counter == 1 and all(lg.alive(k) for k in keys.values())
    p = dl.plan(lg, nd)
    assert p.hits == set(keys.values()) and not p.misses and not p.findings
    assert env.append([env.bundle("b2"), *cert_rows(keys.values())]) is None
    h = env.append([{"op": "revoke", "key": keys[("h",)], "reason": "test"}])
    assert h is not None and h.counter == 2 and h.prev_head == lg.head.head_id()


@needs_ssh
def test_altered_truncated_foreign_and_cert_hash_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch)
    keys, nd = deps(closure())
    certify_all(env, keys)
    lp = env.store / dl.LEDGER
    good = lp.read_bytes()
    lp.write_bytes(good.replace(keys[("h",)].encode(), b"f" * 64))                     # an altered entry
    with pytest.raises(dl.LedgerError, match=dl.R_ALTERED):
        env.open()
    lp.write_bytes(b"\n".join(good.split(b"\n")[:2]) + b"\n")                       # a truncated chain
    with pytest.raises(dl.LedgerError, match=dl.R_TRUNCATED):
        env.open()
    lp.write_bytes(good)
    # the chain rebuilt under a foreign key: head re-signed by a key keys/allowed_signers does not list
    sign.sign(env.store / dl.HEAD, env.foreign, "declcert")
    with pytest.raises(dl.LedgerError, match=dl.R_SIG):
        env.open()
    sign.sign(env.store / dl.HEAD, env.key, "declcert")
    assert env.open().head.counter == 1
    (env.alex / "decls" / "b1.jsonl").write_text("changed", encoding="utf-8")           # certificate file altered
    p = dl.plan(env.open(), nd)
    assert p.findings and p.findings[0].startswith(dl.R_CERT) and not p.hits


@needs_ssh
def test_revocation_propagates_to_dependents_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch)
    keys, nd = deps(closure())
    certify_all(env, keys)
    env.append([{"op": "revoke", "key": keys[("f",)], "reason": "kernel bug found later"}])
    p = dl.plan(env.open(), nd)
    assert set(p.misses) == {keys[("f",)], keys[("g",)]} and p.hits == {keys[("h",)]}
    assert p.misses[keys[("f",)]].startswith("revoked (kernel bug")
    certify_all(env, {("f",): keys[("f",)]}, "b2")              # certified again after the revocation: still dead
    assert keys[("f",)] in dl.plan(env.open(), nd).misses


@needs_ssh
def test_dependency_certified_out_of_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch)
    keys, nd = deps(closure())
    env.append([env.bundle("b1"), {"op": "cert", "key": keys[("g",)], "b": "last"}])
    p = dl.plan(env.open(), nd)
    assert p.misses[keys[("g",)]].startswith(dl.R_ORDER)
    certify_all(env, {("f",): keys[("f",)]}, "b2")                                  # dependency after dependent
    p = dl.plan(env.open(), nd)
    assert p.misses[keys[("g",)]].startswith(dl.R_ORDER) and keys[("f",)] in p.hits


def test_keys_bind_dependencies_and_policy() -> None:
    keys, _ = deps(closure())
    c = closure()
    c[("f",)] = F("def", "a1", "CHANGED", frozenset({("f",)}), frozenset())          # dependency's value only
    k2, _ = deps(c)
    assert k2[("g",)] != keys[("g",)] and k2[("h",)] == keys[("h",)]
    wider = dl.policy_fingerprint(sorted(ALLOWED_AXIOMS | {"sorryAx"}), g3.NANODA_POLICY, TC, PINS)
    base = dl.policy_fingerprint(sorted(ALLOWED_AXIOMS), g3.NANODA_POLICY, TC, PINS)
    assert wider != base
    k3, _ = deps(closure(), wider)
    k4, _ = deps(closure(), base)
    assert not set(k3.values()) & set(k4.values())
    soft_nd: dict[str, object] = {**g3.NANODA_POLICY, "unpermitted_axiom_hard_error": False}
    soft = dl.policy_fingerprint(sorted(ALLOWED_AXIOMS), soft_nd, TC, PINS)
    assert soft != base


@needs_ssh
def test_rollback_fork_and_normal_append(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch)
    keys, _ = deps(closure())
    certify_all(env, keys)
    pin = tmp_path / "pin" / "ledger.pin"
    pin1 = pin.read_bytes()
    old = tmp_path / "old"
    shutil.copytree(env.store, old)
    env.append([{"op": "revoke", "key": keys[("f",)], "reason": "kernel bug"}])
    assert env.open().head.counter == 2
    shutil.rmtree(env.store)
    shutil.copytree(old, env.store)                     # the older signed ledger: f alive again (resurrection)
    with pytest.raises(dl.LedgerError, match=dl.R_ROLLBACK):
        env.open()
    # a fork: from the same counter-1 ledger, another append under a second pin gives counter 2 with another head
    side = tmp_path / "pin2" / "p.pin"
    side.parent.mkdir(mode=0o700)
    side.write_bytes(pin1)
    side.chmod(0o600)
    monkeypatch.setenv(dl.PIN_ENV, str(side))
    env.append([{"op": "revoke", "key": keys[("h",)], "reason": "other branch"}])
    monkeypatch.setenv(dl.PIN_ENV, str(pin))
    with pytest.raises(dl.LedgerError, match=dl.R_FORK):
        env.open()


@needs_ssh
def test_ledger_ahead_of_its_checkpoint_is_accepted_and_missing_checkpoint_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch)
    keys, _ = deps(closure())
    certify_all(env, keys)
    pin = tmp_path / "pin" / "ledger.pin"
    old_pin = pin.read_bytes()
    env.append([{"op": "revoke", "key": keys[("h",)], "reason": "x"}])
    pin.write_bytes(old_pin)                                                     # checkpoint one append behind
    assert env.open().head.counter == 2
    pin.unlink()
    with pytest.raises(dl.LedgerError, match=dl.R_NO_CHECKPOINT):
        env.open()


def test_temp_axioms_refuse_uncertified_and_definitions(tmp_path: Path) -> None:
    src = (REPO / "gates" / "fixtures" / "declledger" / "_export" / "x.ndjson")
    if not src.is_file():
        pytest.skip("fixture export not built")
    facts = g3.declcert_facts(src)
    keys = declcert.compute_keys(facts, TC, PINS, "p")
    thm = next(n for n, f in facts.items() if f.kind == "thm")
    df = next(n for n, f in facts.items() if f.kind == "def")
    rw = tmp_path / "rw.ndjson"
    g3.rewrite_export(src, rw, {thm})

    def judged(hits: set[str]) -> tuple[set[declcert.Name], list[str]]:
        rep = Report("G3")
        plan = [f"F {'0' * 64} {'0' * 64}", *(f"N {i} 0 0 0" if k in hits else "N - 0 - 0"
                                              for i, k in enumerate(dict.fromkeys(keys.values()), 1))]
        return g3.judge_copy("u", rep, g3.scan_export(rw)["axioms"], plan, src, rw, facts, keys).axioms, rep.findings
    ok, found = judged({keys[thm]})
    assert ok == {thm} and not found
    ok, found = judged(set())
    assert not ok and found[0].startswith("u: uncertified theorem turned into an axiom")
    lines = src.read_text(encoding="utf-8").splitlines(keepends=True)
    tbl: dict[int, declcert.Name] = {0: ()}
    out: list[str] = []
    for ln in lines:
        if ln.startswith('{"in"'):
            o = cast(dict[str, Any], json.loads(ln))
            s = o["str"] if "str" in o else o["num"]
            tbl[o["in"]] = tbl[s["pre"]] + ((s["str"],) if "str" in o else (s["i"],))
        if ln.startswith('{"def"') and tbl[json.loads(ln)["def"]["name"]] == df:
            b = cast(dict[str, Any], json.loads(ln)["def"])
            ln = json.dumps({"axiom": {"name": b["name"], "levelParams": b["levelParams"], "type": b["type"],
                                       "isUnsafe": False}}) + "\n"
        out.append(ln)
    rw.write_text("".join(out), encoding="utf-8")
    ok, found = judged(set(keys.values()))
    assert not ok and found[0].startswith("u: definition turned into an axiom")


def test_ledger_applies_in_cold_and_self_test_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-declaration certificates are certification, not a reused verdict: CUSTODES_COLD=1 (release runs, set by
    the runner) and the advanced self-test's G3 runs on the real targets go through the ledger. Only
    CUSTODES_DECLLEDGER=off, a --fresh-closure audit, the tamper hook and G0 fixture targets bypass it."""
    monkeypatch.setenv(dl.OFF_ENV, "on")
    monkeypatch.setenv("CUSTODES_COLD", "1")
    for t in ("custodes", "physcheck", "liorhybrid"):
        assert g3.ledger_applies_to(REPO / "targets" / f"{t}.toml", {}, False, None) == "", t
    assert g3.ledger_applies_to(REPO / "targets" / "custodes.toml", {}, True, None) == "--fresh-closure audit"
    fx = REPO / "gates" / "fixtures" / "g3" / "pass_decide" / "target.toml"
    assert g3.ledger_applies_to(fx, {}, False, None).startswith("G0 fixture target")
    # a ledger hit never puts the unit on rep.reused, so no "REUSED G3" line: run_gates and the runner see PASS
    src = Path(g3.__file__).read_text(encoding="utf-8")
    assert "rep.reused.append" not in src[src.index("if look is not None and look.record is not None and look.whole:"):src.index("REUSED BY KEY (ledger unit")]


# ------------------------------------------------------------------------------------------- G3 end to end

def run_g3(case: Path, monkeypatch: pytest.MonkeyPatch, spy: list[str]) -> tuple[int, Report]:
    def no_preflight(*a: object, **k: object) -> None:
        return None

    keep_g3(g3, monkeypatch)
    monkeypatch.setattr(g3, "run_preflight", no_preflight)
    monkeypatch.setattr(sys, "argv", ["g3_replay.py", "--target", str(case / "target.toml")])
    g3._OLEAN_SETS.clear()  # pyright: ignore[reportPrivateUsage]
    orig = g3._timed  # pyright: ignore[reportPrivateUsage]

    def timed(cmd: list[str], cwd: Path, cap: str | None = None) -> object:
        spy.append(" ".join(cmd))
        return orig(cmd, cwd, cap)

    monkeypatch.setattr(g3, "_timed", timed)
    orig_export = g3.export_modules

    def export(*a: object, **k: object) -> None:
        spy.append("export")
        orig_export(*a, **k)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(g3, "export_modules", export)
    reports: list[Report] = []
    orig_finish = Report.finish

    def keep(self: Report) -> int:
        reports.append(self)
        return orig_finish(self)

    monkeypatch.setattr(Report, "finish", keep)
    return g3.gate(), reports[-1]


def ledger_case(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Env]:
    env = Env(tmp, monkeypatch)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(env.key))
    monkeypatch.setenv(dl.OFF_ENV, "on")
    case = tmp / "case"
    shutil.copytree(REPO / "gates/fixtures/g3/pass_decide", case)
    with open(case / "target.toml", "a", encoding="utf-8") as fh:
        fh.write(f'signers_root = "{env.root}"\n')
    return case, env


@pytest.mark.lean_kernel
@needs_lean
@needs_ssh
def test_g3_cold_then_unchanged_then_one_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case, env = ledger_case(tmp_path, monkeypatch)
    spy: list[str] = []
    code, rep = run_g3(case, monkeypatch, spy)
    assert code == 0, rep.findings
    assert any("--from-export" in s for s in spy) and "export" in spy
    assert any(n.startswith("ledger: certified fresh") and "appended" in n for n in rep.notes), rep.notes
    lg = env.open()
    assert lg.head.counter == 1 and lg.units and lg.pathb
    # (b) unchanged: no export, no kernel
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)
    assert code == 0, rep.findings
    assert spy == [], spy
    assert any("REUSED BY KEY" in n for n in rep.notes) and not rep.reused
    # (c) one line: the proof of `hidden` changes; everything else is reused by key
    x = case / "X.lean"
    x.write_text(x.read_text(encoding="utf-8").replace("hidden : 3 * 7 = 21 := rfl", "hidden : 3 * 7 = 21 := by decide"),
                 encoding="utf-8")
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)
    assert code == 0, rep.findings
    assert "export" in spy and any("--from-export" in s for s in spy)
    note = next(n for n in rep.notes if ": ledger: " in n and "reused by key" in n)
    assert "checked in full" in note and "theorems checked as axioms" in note
    assert env.open().head.counter == 2
