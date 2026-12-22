"""Incremental equals cold (STRUCTURES_PLAN N2), as a property test on a small Lean file (not the real target).

From a fixed recorded seed, N random edits are applied one after another. After each edit G3 runs twice on the
same edited tree: incrementally, against the ledger the earlier runs filled, and cold, in a fresh Alexandria
store with an empty ledger. Per declaration of the replayed closure, both runs must give the same verdict: the
same node key (computed from each run's own export) and the same outcome (the key alive in that run's ledger
after the run, with G3 passing). The edits cover a proof body change, a statement change, a dependency changed
under an unchanged dependent, and a declaration deleted (and restored).

N and the seed: CUSTODES_N2_EDITS (default 8), CUSTODES_N2_SEED (default 20261218). With CUSTODES_N2_REPORT set,
the edits, mismatches and times are written there as JSON. Keys are throwaway keys in pytest's temporary folder."""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import ELAN_BIN  # noqa: E402
from custodes_cert import declcert, declledger as dl  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.lean_kernel,
              pytest.mark.skipif(not (Path(ELAN_BIN) / "lake").exists(), reason="no Lean toolchain (elan)"),
              pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")]

# The file is a `prelude` file: it imports nothing, not even Lean's Init, so G3's replayed closure is exactly the
# declarations below (v0.1.8.2, optimization F1). Before, the file used Nat and imported Init by default, and each of
# the 17 G3 runs (one first run, then an incremental and a cold run per edit) replayed Init's closure: 989.6 s of the
# 1,168.6 s pytest_lean step on 18 Dec 2026. The law under test (incremental equals cold, per declaration) and the
# four kinds of edit are unchanged; every run stays cold or incremental as before, with nothing reused.
HEADER = ("prelude\nuniverse u\ninductive N : Type where\n  | z : N\n  | s : N \u2192 N\n"
          "inductive E {\u03b1 : Sort u} (a : \u03b1) : \u03b1 \u2192 Prop where\n  | refl : E a a\n")
# toggle -> (edit type, text when off, text when on); the file is HEADER, then these in this order
PARTS: list[tuple[str, str, str, str]] = [
    ("f_body", "dependency changed under an unchanged dependent",
     "def f (n : N) : N := N.s n\n", "def f (n : N) : N := (fun m => N.s m) n\n"),
    ("f_pos", "proof body change",
     "theorem f_pos (n : N) : E (f n) (N.s n) := E.refl\n",
     "theorem f_pos (n : N) : E (f n) (N.s n) := @E.refl N (N.s n)\n"),
    ("g", "", "def g (n : N) : N := f (f n)\n", "def g (n : N) : N := f (f n)\n"),
    ("g_eq", "", "theorem g_eq (n : N) : E (g n) (f (f n)) := E.refl\n",
     "theorem g_eq (n : N) : E (g n) (f (f n)) := E.refl\n"),
    ("h1_stmt", "statement change", "theorem h1 : E (f N.z) (N.s N.z) := E.refl\n",
     "theorem h1 : E (g N.z) (N.s (N.s N.z)) := E.refl\n"),
    ("h2_proof", "proof body change", "theorem h2 : E (g (N.s N.z)) (N.s (N.s (N.s N.z))) := E.refl\n",
     "theorem h2 : E (g (N.s N.z)) (N.s (N.s (N.s N.z))) := @E.refl N (g (N.s N.z))\n"),
    ("h3_gone", "declaration deletion", "theorem h3 : E N.z N.z := E.refl\n", ""),
]
EDITABLE = [p[0] for p in PARTS if p[1]]
RUN_G3 = """
import sys
repo, target = sys.argv[1], sys.argv[2]
sys.path[:0] = [repo, repo + "/python"]
from gates import g3_replay as g
def no_preflight(*a, **k):
    return None
g.run_preflight = no_preflight
sys.argv = ["g3_replay.py", "--target", target]
g.main_wrapper("G3", g.gate)
"""
# The planted fault of N2 (v0.1.8.2): the incremental side keeps every declaration's FIRST node key (stored in
# N2_STALE_KEYS between its runs), as an incremental checker that never invalidates would. Its ledger then vouches
# for stale keys, and the comparison with cold must report mismatches (test_sabotage_stale_keys_are_caught).
RUN_G3_STALE = """
import json, os, sys
repo = sys.argv[1]
sys.path[:0] = [repo, repo + "/python"]
from custodes_cert import declcert as dc
_real = dc.compute_keys
def stale(facts, *a, **k):
    keys = _real(facts, *a, **k)
    p = os.environ["N2_STALE_KEYS"]
    old = json.load(open(p)) if os.path.exists(p) else {}
    out = type(keys)((n, old.get(str(n), v)) for n, v in keys.items())
    json.dump({str(n): v for n, v in out.items()}, open(p, "w"))
    return out
dc.compute_keys = stale
""" + RUN_G3


def text(state: dict[str, bool]) -> str:
    return HEADER + "".join(on if state[k] else off for k, _, off, on in PARTS)


class Side:
    """One Alexandria store with its ledger and pin."""

    def __init__(self, base: Path, key: Path, root: Path, script: str = RUN_G3) -> None:
        self.alex, self.pin, self.key, self.root = base / "alex", base / "pin" / "p.pin", key, root
        self.script, self.stale = script, base / "stale_keys.json"

    def env(self) -> dict[str, str]:
        return {**os.environ, "CUSTODES_ALEXANDRIA": str(self.alex), "CUSTODES_SIGNING_KEY": str(self.key),
                "CUSTODES_DECLLEDGER": "on", "CUSTODES_DECLLEDGER_PIN": str(self.pin),
                "PYTHONPATH": str(REPO / "python"), "PYTHONDONTWRITEBYTECODE": "1", "N2_STALE_KEYS": str(self.stale)}

    def run(self, case: Path) -> tuple[int, float, str]:
        """G3 in its own process, with the preflight skipped (it refuses test hooks such as signers_root outside
        gates/fixtures; tests/test_declledger.py skips it the same way)."""
        t0 = time.monotonic()
        r = subprocess.run([sys.executable, "-c", self.script, str(REPO), str(case / "target.toml")], env=self.env(),
                           capture_output=True, text=True, check=False)
        return r.returncode, time.monotonic() - t0, r.stdout + r.stderr

    def ledger(self, monkeypatch: pytest.MonkeyPatch) -> dl.Ledger:
        store = self.alex / "ledger"
        monkeypatch.setenv(dl.PIN_ENV, str(self.pin))
        return dl.open_ledger(store, self.root, dl.checkpoints(store, self.root))

    def verdicts(self, monkeypatch: pytest.MonkeyPatch, ok: bool) -> dict[str, tuple[str, str]]:
        """name -> (node key, PASS/FAIL), from this store's one cached export and its ledger."""
        store = self.alex / "ledger"
        exports = sorted(store.glob("exports/*/x.ndjson"))
        assert len(exports) == 1, exports
        facts = g3.declcert_facts(exports[0])
        host = REPO / "lean"
        tc = (host / "lean-toolchain").read_text(encoding="utf-8").strip()
        pins = g3._pins(tc)  # pyright: ignore[reportPrivateUsage]
        keys = declcert.compute_keys(facts, tc, pins, g3.policy_of(host))
        lg = self.ledger(monkeypatch)
        return {g3.dotted(n): (k, "PASS" if ok and lg.alive(k) else "FAIL") for n, k in keys.items()}


def n2_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_edits: int, seed: int,
           script: str = RUN_G3) -> dict[str, object]:
    """The property run: n_edits seeded edits, each checked incrementally (with `script`) and cold; the report."""
    rng = random.Random(seed)
    key = tmp_path / "k" / "n2"
    key.parent.mkdir()
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "n2", "-f", str(key)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)
    root = tmp_path / "root"
    (root / "keys").mkdir(parents=True)
    pub = key.with_suffix(".pub").read_text(encoding="utf-8").strip()
    (root / "keys" / "allowed_signers").write_text(f'n2@test namespaces="custodes.declcert/1" {pub}\n',
                                                    encoding="utf-8")
    case = tmp_path / "case"
    case.mkdir()
    (case / "target.toml").write_text(
        f'name = "n2"\nroot = "."\n[lean]\nmode = "file"\nfiles = ["X.lean"]\n'
        f'[replay]\nfiles = ["X.lean"]\nledger = true\nsigners_root = "{root}"\n', encoding="utf-8")
    state = {k: False for k, *_ in PARTS}
    inc = Side(tmp_path / "inc", key, root, script)
    (case / "X.lean").write_text(text(state), encoding="utf-8")
    code, t_first, out = inc.run(case)
    assert code == 0, out[-3000:]
    rows: list[dict[str, object]] = []
    mismatches: list[str] = []
    for i in range(n_edits):
        which = rng.choice(EDITABLE)
        state[which] = not state[which]
        kind = next(p[1] for p in PARTS if p[0] == which)
        (case / "X.lean").write_text(text(state), encoding="utf-8")
        code_i, t_i, out_i = inc.run(case)
        cold_case = tmp_path / f"cold{i}"
        shutil.copytree(case, cold_case)
        cold = Side(tmp_path / f"cold{i}-store", key, root)
        code_c, t_c, out_c = cold.run(cold_case)
        assert code_c == 0, out_c[-3000:]
        vc = cold.verdicts(monkeypatch, code_c == 0)
        whole = re.search(r"REUSED BY KEY \(ledger unit ([0-9a-f]{16})", out_i)
        diff: list[str] = []
        if whole is not None:
            # the unit was reused whole (no export this run; the cache for it may have been pruned): the incremental
            # verdict is the unit record's node key set, which must equal the cold run's, every key alive
            recs = sorted((inc.alex / "ledger" / "units").glob(f"{whole.group(1)}*.json"))
            assert len(recs) == 1, recs
            rec = cast(dict[str, list[object]], json.loads(recs[0].read_text(encoding="utf-8")))
            nodes = {str(x) for x in rec["node_keys"]}
            if nodes != {k for k, _ in vc.values()}:
                diff.append(f"edit {i + 1} ({which}): reused unit's node keys differ from cold: "
                            f"{len(nodes ^ {k for k, _ in vc.values()})} keys")
            lg = inc.ledger(monkeypatch)
            vi = {n: (k, "PASS" if code_i == 0 and k in nodes and lg.alive(k) else "FAIL") for n, (k, _) in vc.items()}
        else:
            vi = inc.verdicts(monkeypatch, code_i == 0)
        diff += [f"edit {i + 1} ({which}): {n}: incremental {vi.get(n)}, cold {vc.get(n)}"
                 for n in sorted(set(vi) | set(vc)) if vi.get(n) != vc.get(n)]
        mismatches += diff
        reused = next((ln for ln in out_i.splitlines() if "ledger: certified fresh" in ln), "")
        first_fail = next((ln for ln in out_i.splitlines() if ln.startswith("FAIL")), "")
        rows.append({"edit": i + 1, "toggle": which, "type": kind, "declarations": len(vc),
                     "incremental_exit": code_i, "incremental_first_fail": first_fail[:300],
                     "incremental_s": round(t_i, 1), "cold_s": round(t_c, 1), "mismatches": len(diff),
                     "incremental_ledger_note": reused.split("G3: ", 1)[-1][:300]})
        shutil.rmtree(cold_case)
    report: dict[str, object] = {"seed": seed, "edits": n_edits, "first_cold_fill_s": round(t_first, 1), "rows": rows,
              "mismatches": mismatches, "types_covered": sorted({str(r["type"]) for r in rows})}
    return report


def test_incremental_equals_cold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    n_edits = int(os.environ.get("CUSTODES_N2_EDITS", "8"))
    seed = int(os.environ.get("CUSTODES_N2_SEED", "20261218"))
    report = n2_run(tmp_path, monkeypatch, n_edits, seed)
    if os.environ.get("CUSTODES_N2_REPORT"):
        Path(os.environ["CUSTODES_N2_REPORT"]).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    assert not report["mismatches"], report["mismatches"]
    covered = cast(list[str], report["types_covered"])
    if n_edits >= 8:
        assert len(covered) == 4, covered


def test_sabotage_stale_keys_are_caught(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The planted fault: an incremental side that never re-keys. Three edits from the same seed (the first is a
    proof body change, which changes a key); the comparison with cold must report mismatches."""
    report = n2_run(tmp_path, monkeypatch, 3, 20261218, RUN_G3_STALE)
    assert report["mismatches"], report["rows"]
