"""The pass ledger (v0.1.8.1 step 18, speed item 1), as a gate G0 can test: the real ledger
(python/custodes_cert/passledger.py: key_of, lookup, record) and G3's own use of it (gates/g3_replay.py:
ledger_applies) on one planted case.

Usage: python3 gates/passledger_check.py --case CASE/case.toml

A case names one `scenario`. The script builds a temporary git checkout with keys/allowed_signers for a throwaway
ssh-keygen key allowed custodes.passledger/1 (no private key is ever committed), points the ledger into the
temporary folder, sets CUSTODES_COLD explicitly (G0 itself runs cold), records the planted entry and then asks
the ledger for a reusable verdict on the current inputs, as a step about to run would. Anything that is not a
reuse is a finding naming the decision and its reason; a reuse leaves the gate PASS, so G0, which expects the
refusal, catches a ledger that lets the planted entry through.

    [case]
    scenario = "fail_entry"   # pass | fail_entry | error_entry | timeout_entry | stale_key | forged |
                              # tampered_verdict | record_only | release | release_warm | g0

`release` is a cold release (`--release --cold`, v0.2) and `release_warm` a warm one (the default, A30 as amended
19 December 2026), each with the environment the runner builds for it (custodes_cert.runner.run_env).

Exit 0 the verdict was reused (the pass case only), 1 it was routed to verification or refused (reason printed)."""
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
from gates.common import CUSTODES, GateError, Report, main_wrapper, toml_loads  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import passledger, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402

STEP = "g3:fixture"


def keygen(d: Path, label: str) -> tuple[Path, str]:
    key = d / label
    r = subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", label, "-f", str(key)],
                       capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=False)
    if r.returncode != 0:
        raise GateError(f"ssh-keygen failed: {r.stderr.strip()[-300:]}")
    pub = key.with_suffix(".pub").read_text(encoding="utf-8").split()
    return key, f"{pub[0]} {pub[1]}"


class World:
    """A temporary git checkout whose battery key may sign custodes.passledger/1, and a ledger outside it."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.root = tmp / "checkout"
        (self.root / "keys").mkdir(parents=True)
        self.key, pub = keygen(tmp, "battery")
        (self.root / "keys" / "allowed_signers").write_text(
            f'battery@fixture namespaces="{sign.NAMESPACES[passledger.KIND]}" {pub}\n', encoding="utf-8")
        (self.root / "Proof.lean").write_text("theorem t : 1 + 1 = 2 := rfl\n", encoding="utf-8")
        r = subprocess.run(["git", "init", "-q", str(self.root)], capture_output=True, text=True, timeout=60,
                           check=False)
        if r.returncode != 0:
            raise GateError(f"git init failed: {r.stderr.strip()[-300:]}")
        os.environ["CUSTODES_SIGNING_KEY"] = str(self.key)
        os.environ["CUSTODES_PASS_LEDGER"] = str(tmp / "ledger")
        os.environ["CUSTODES_COLD"] = "0"

    def inputs(self) -> list[passledger.Input]:
        """The inputs a G3 entry is keyed by: the tree hash, a pinned binary, the toolchain, the step's code."""
        return [passledger.tree_input("target", self.root),
                passledger.bytes_input("binary:nanoda_bin@leanprover/lean4:v4.35.0", b"nanoda 0.4.19\n"),
                passledger.bytes_input("toolchain:leanprover/lean4:v4.35.0", b"leanprover/lean4:v4.35.0"),
                passledger.bytes_input("code:gates/g3_replay.py", b"# gate code\n"),
                passledger.config_input("mode", {"gate": "G3", "mode": "default"})]

    def record(self, verdict: str, record_only: bool = False) -> Path:
        p, why = passledger.record(self.root, STEP, self.inputs(), verdict, record_only=record_only,
                                   fields={"run": "fixture-run"})
        if p is None:
            raise GateError(f"the fixture could not record its entry: {why}")
        return p


def attempt(rep: Report, w: World, *, release: bool = False, g0: bool = False) -> None:
    """A step about to run asks for a reusable verdict on the current inputs: a reuse leaves the gate PASS."""
    ans = passledger.lookup(w.root, STEP, w.inputs(), release=release, g0=g0)
    if ans.reusable:
        rep.note(ans.reason)
        rep.reused.append(STEP)
    else:
        rep.fail(ans.reason)


def s_pass(rep: Report, w: World) -> None:              # a PASS for exactly these inputs: reused
    w.record("PASS")
    attempt(rep, w)


def s_fail_entry(rep: Report, w: World) -> None:        # a FAIL offered for reuse
    w.record("FAIL")
    attempt(rep, w)


def s_error_entry(rep: Report, w: World) -> None:
    w.record("ERROR")
    attempt(rep, w)


def s_timeout_entry(rep: Report, w: World) -> None:
    w.record("TIMEOUT")
    attempt(rep, w)


def s_stale_key(rep: Report, w: World) -> None:         # a PASS for the tree before a proof was edited
    w.record("PASS")
    (w.root / "Proof.lean").write_text("theorem t : 1 + 1 = 2 := by decide\n", encoding="utf-8")
    attempt(rep, w)


def s_forged(rep: Report, w: World) -> None:            # a PASS entry signed by a key nobody allowed
    p = passledger.entry_path(w.root, STEP, passledger.key_of(w.inputs()))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(canonical({"schema": passledger.SCHEMA, "step": STEP, "key": passledger.key_of(w.inputs()),
                            "inputs": sorted([n, d] for n, d in w.inputs()), "verdict": "PASS", "record_only": False,
                            "run": "forged", "date": "2026-12-18T00:00:00Z"}), encoding="utf-8")
    intruder, _ = keygen(w.tmp, "intruder")
    sign.sign(p, intruder, passledger.KIND)
    attempt(rep, w)


def s_tampered_verdict(rep: Report, w: World) -> None:  # a signed FAIL edited to PASS after signing
    p = w.record("FAIL")
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["verdict"] = "PASS"
    p.write_text(canonical(doc), encoding="utf-8")
    attempt(rep, w)


def s_record_only(rep: Report, w: World) -> None:       # a PASS of a record-only step (it never decides)
    w.record("PASS", record_only=True)
    attempt(rep, w)


def release_env(cold: bool, w: World) -> None:
    """The environment of a release run as the runner builds it (runner.run_env), with or without --cold."""
    from custodes_cert import runner
    env = runner.run_env(w.root, runner.RunConfig(release=True, cold=cold))
    for v in ("CUSTODES_COLD", "CUSTODES_G3_RELEASE_COLD"):
        os.environ[v] = env.get(v, "0")


def s_release(rep: Report, w: World) -> None:           # a --cold release asks for a reused verdict (A30)
    from gates import g3_replay
    w.record("PASS")
    release_env(True, w)
    why = g3_replay.ledger_applies(w.root / "target.toml", True, False)
    if why:
        rep.note(f"G3 does not consult the ledger: {why}")
    attempt(rep, w, release=True)


def s_release_warm(rep: Report, w: World) -> None:      # a warm release asks: a verified PASS is reused (A30 amended)
    w.record("PASS")
    release_env(False, w)
    attempt(rep, w, release=True)


def s_g0(rep: Report, w: World) -> None:                # G0 runs cold and never reuses (A30)
    w.record("PASS")
    os.environ["CUSTODES_COLD"] = "1"
    attempt(rep, w, g0=True)


SCENARIOS: dict[str, Callable[[Report, World], None]] = {
    "pass": s_pass, "fail_entry": s_fail_entry, "error_entry": s_error_entry, "timeout_entry": s_timeout_entry,
    "stale_key": s_stale_key, "forged": s_forged, "tampered_verdict": s_tampered_verdict,
    "record_only": s_record_only, "release": s_release, "release_warm": s_release_warm, "g0": s_g0}


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    case = toml_loads(Path(a.case).read_text(encoding="utf-8"))
    scen = str(case.get("case", {}).get("scenario", ""))
    if scen not in SCENARIOS:
        raise GateError(f"unknown scenario {scen!r} (one of {', '.join(SCENARIOS)})")
    rep = Report("PASSLEDGER")
    with tempfile.TemporaryDirectory(prefix="passledger-case-") as td:
        SCENARIOS[scen](rep, World(Path(td)))
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("PASSLEDGER", gate)
