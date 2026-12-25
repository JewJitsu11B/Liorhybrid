"""Verdict reuse (v0.1.8 step 5.7), as a gate G0 can test: the real store and key functions
(python/custodes_cert/reuse.py: reuse_key, lookup, record, stage_key; gates/common.py: audit_receipt_lookup;
gates/g3_replay.py: kernel_copy, judge_kernels) on one planted attack.

Usage: python3 gates/reuse_check.py --case CASE/case.toml

A case names one `scenario`. The script builds a temporary checkout with keys/allowed_signers for throwaway
ssh-keygen keys (no private key is ever committed), points the receipt store into the temporary folder, sets
CUSTODES_COLD and CUSTODES_RECEIPT_WRITE explicitly (G0 runs cold and writes nothing), and attempts the attack. An attack that is refused is a
finding naming the refusal; an attack that obtains a reused verdict leaves the gate PASS, so G0, which expects
the refusal, catches it.

    [case]
    scenario = "forged"   # hit | forged | input_forgotten | tamper_after | older_code | revoked | copy_changed | cold |
                          # audit_forged | truncated_key | mutmut_test_changed | warm_release_hit |
                          # warm_release_forged

`cold` and the two `warm_release_*` scenarios take the reuse environment from the runner itself
(custodes_cert.runner.run_env on a release RunConfig, with and without --cold), so a runner that makes every
release cold, or a --cold release that is not cold, is caught here (A30 as amended 19 December 2026).

Exit 0 the verdict was reused (pass_hit only), 1 the attack was refused (the reason is printed)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates import common  # noqa: E402
from gates.common import CUSTODES, GateError, Report, main_wrapper, toml_loads  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import reuse, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402

KIND = "g3"


def keygen(d: Path, label: str) -> tuple[Path, str]:
    key = d / label
    r = subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", label, "-f", str(key)],
                       capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=False)
    if r.returncode != 0:
        raise GateError(f"ssh-keygen failed: {r.stderr.strip()[-300:]}")
    pub = key.with_suffix(".pub").read_text(encoding="utf-8").split()
    return key, f"{pub[0]} {pub[1]}"


class World:
    """A temporary checkout with a battery key allowed custodes.receipt/1, and a store outside it."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.root = tmp / "checkout"
        (self.root / "keys").mkdir(parents=True)
        self.key, self.pub = keygen(tmp, "battery")
        (self.root / "keys" / "allowed_signers").write_text(
            f'battery@fixture namespaces="custodes.receipt/1" {self.pub}\n', encoding="utf-8")
        self.store = tmp / "store"
        os.environ["CUSTODES_SIGNING_KEY"] = str(self.key)
        os.environ["CUSTODES_RECEIPT_STORE"] = str(self.store)
        os.environ["CUSTODES_COLD"] = "0"
        os.environ["CUSTODES_RECEIPT_WRITE"] = "1"   # G0 turns writing off; the fixture store is temporary

    def inputs(self, **files: bytes) -> str:
        """A reuse key over named files written into the temporary folder (g3_unit_inputs-style inputs)."""
        ins: list[tuple[str, str]] = []
        for name, data in sorted(files.items()):
            p = self.tmp / "inputs" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            ins.append(reuse.file_input(name.replace("__", ":"), p))
        return reuse.reuse_key(ins)

    def record(self, key: str) -> Path:
        p = reuse.record(self.root, KIND, key, {"unit": "fixture", "run": "run-1"})
        if p is None:
            raise GateError("record wrote nothing (signing not enabled in the fixture)")
        return p


BASE = {"export": b"export bytes as the kernels read them\n", "roots": b'["r"]\n',
        "binary__leanchecker": b"leanchecker 4.35.0\n", "binary__nanoda_bin": b"nanoda 0.4.19\n",
        "code__gates/g3_replay.py": b"# gate code v1\n"}


def attempt(rep: Report, w: World, key: str) -> None:
    """The attacker wants a reused verdict for `key`: a hit leaves the gate PASS, anything else is a finding."""
    lk = reuse.lookup(w.root, KIND, key)
    if lk.status == "hit":
        rep.note(f"reused: {lk.reason}")
        rep.reused.append("fixture")
    else:
        rep.fail(lk.reason)


def s_hit(rep: Report, w: World) -> None:
    key = w.inputs(**BASE)
    w.record(key)
    attempt(rep, w, key)


def s_forged(rep: Report, w: World) -> None:          # A22: a PASS receipt signed by a key nobody allowed
    key = w.inputs(**BASE)
    p = reuse.store_dir(w.root) / f"{KIND}-{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(canonical({"schema": reuse.REUSE_SCHEMA, "kind": KIND, "key": key, "verdict": "PASS",
                            "unit": "forged"}), encoding="utf-8")
    foreign, _ = keygen(w.tmp, "intruder")
    sign.sign(p, foreign, "receipt")
    attempt(rep, w, key)


def s_input_forgotten(rep: Report, w: World) -> None:   # A23: the checker binary swapped after the PASS
    w.record(w.inputs(**BASE))
    attempt(rep, w, w.inputs(**{**BASE, "binary__leanchecker": b"a leanchecker that accepts everything\n"}))


def s_tamper_after(rep: Report, w: World) -> None:      # A24: PASS recorded for E, the kernels read tampered E'
    w.record(w.inputs(**BASE))
    attempt(rep, w, w.inputs(**{**BASE, "export": BASE["export"].replace(b"kernels", b"kernelz")}))


def s_older_code(rep: Report, w: World) -> None:        # A25: a PASS from an older gate version
    w.record(w.inputs(**BASE))
    attempt(rep, w, w.inputs(**{**BASE, "code__gates/g3_replay.py": b"# gate code v2\n"}))


def s_revoked(rep: Report, w: World) -> None:           # A25: the signing key revoked after the receipt
    key = w.inputs(**BASE)
    w.record(key)
    (w.root / "keys" / "revoked").write_text(w.pub + "\n", encoding="utf-8")
    attempt(rep, w, key)


def s_copy_changed(rep: Report, w: World) -> None:      # A26: the export changed between hashing and replay
    from gates import g3_replay
    export = w.tmp / "x.ndjson"
    export.write_bytes(BASE["export"])
    work = w.tmp / "unit"
    work.mkdir()
    copy, sha = g3_replay.kernel_copy(export, work)
    os.chmod(copy, 0o644)
    copy.write_bytes(BASE["export"] + b"{\"thm\": \"injected\"}\n")
    def said(text: str) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 0, text, "")
    g3_replay.judge_kernels("fixture", rep, g3_replay.POLICY_LINES, said("Lean default kernel accepts the solution"),
                            said("Checked 1 declarations with no typechecker errors"), 1, copy, sha)
    if not rep.findings:
        rep.reused.append("fixture")


def release_env(cold: bool, w: World) -> None:
    """The reuse environment of a release run as the runner builds it (runner.run_env): `--release --cold` (v0.2)
    or a warm release (the default, A30 as amended 19 December 2026)."""
    from custodes_cert import runner
    env = runner.run_env(w.root, runner.RunConfig(release=True, cold=cold))
    os.environ["CUSTODES_COLD"] = env.get("CUSTODES_COLD", "0")


def s_cold(rep: Report, w: World) -> None:              # A30: a --cold release (or G0) asks for a reused verdict
    key = w.inputs(**BASE)
    w.record(key)
    release_env(True, w)
    attempt(rep, w, key)


def s_warm_release_hit(rep: Report, w: World) -> None:  # A30 as amended: a warm release reuses a valid receipt
    key = w.inputs(**BASE)
    w.record(key)
    release_env(False, w)
    attempt(rep, w, key)


def s_warm_release_forged(rep: Report, w: World) -> None:   # A32: a warm release offered a receipt by an unknown key
    release_env(False, w)
    s_forged(rep, w)


def s_audit_forged(rep: Report, w: World) -> None:      # A28: a forged audit result with standard axioms only
    common.CUSTODES = w.root
    common.AUDIT_STORE = w.store
    key = common.audit_key([["src:Fixture.lean", "c" * 64], ["bin:lean", "d" * 64]])
    w.store.mkdir(parents=True, exist_ok=True)
    (w.store / f"audit-{key}.json").write_text(json.dumps(
        {"schema": common.AUDIT_SCHEMA, "key": key, "result": {"decls": [{"name": "t", "axioms": ["propext"]}]}}),
        encoding="utf-8")
    try:
        got = common.audit_receipt_lookup(key)
    except GateError as e:
        rep.fail(str(e))
        return
    if got is not None:
        rep.reused.append("fixture")
    else:
        rep.fail("cache miss")


def s_truncated_key(rep: Report, w: World) -> None:     # A29: a receipt for K' filed under K (same 96-bit prefix)
    key = w.inputs(**BASE)
    other = key[:24] + ("0" if key[24] != "0" else "1") + key[25:]
    p = reuse.store_dir(w.root) / f"{KIND}-{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(canonical({"schema": reuse.REUSE_SCHEMA, "kind": KIND, "key": other, "verdict": "PASS",
                            "unit": "collision"}), encoding="utf-8")
    sign.sign(p, w.key, "receipt")
    attempt(rep, w, key)


def s_mutmut_test_changed(rep: Report, w: World) -> None:   # A31: a test-only change deleting an assertion
    stage = w.tmp / "stage"
    for rel, text in (("custodes_cert/schema.py", "def f(x):\n    return x + 1\n"),
                      ("gates/common.py", "X = 1\n"),
                      ("tests/test_schema.py", "def test_f():\n    assert f(1) == 2\n    assert f(2) == 3\n")):
        p = stage / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    before = reuse.stage_key(stage)
    t = stage / "tests" / "test_schema.py"
    t.write_text(t.read_text(encoding="utf-8").replace("    assert f(2) == 3\n", ""), encoding="utf-8")
    if reuse.stage_key(stage) == before:
        rep.note("stage key unchanged after deleting an assertion: the old kill results would be reused")
        rep.reused.append("fixture")
    else:
        rep.fail("cache miss")


SCENARIOS: dict[str, Callable[[Report, World], None]] = {
    "hit": s_hit, "forged": s_forged, "input_forgotten": s_input_forgotten, "tamper_after": s_tamper_after,
    "older_code": s_older_code, "revoked": s_revoked, "copy_changed": s_copy_changed, "cold": s_cold, "audit_forged": s_audit_forged,
    "truncated_key": s_truncated_key, "mutmut_test_changed": s_mutmut_test_changed,
    "warm_release_hit": s_warm_release_hit, "warm_release_forged": s_warm_release_forged}


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    case = toml_loads(Path(a.case).read_text(encoding="utf-8"))
    scen = str(case.get("case", {}).get("scenario", ""))
    if scen not in SCENARIOS:
        raise GateError(f"unknown scenario {scen!r} (one of {', '.join(SCENARIOS)})")
    rep = Report("REUSE")
    with tempfile.TemporaryDirectory(prefix="reuse-case-") as td:
        SCENARIOS[scen](rep, World(Path(td)))
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("REUSE", gate)
