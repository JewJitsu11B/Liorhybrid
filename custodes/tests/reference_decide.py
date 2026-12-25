"""A reference copy, only to compare with: the decisions of G3 as Python made them until v0.1.9.1 (commit 31fe6529, the last
one before gates/g3_replay.py asked custodes-decide). Two whole files, byte for byte as they were committed (their git blob
ids are checked on loading), in tests/fixtures/: `G3` is that gates/g3_replay.py and `DL` that custodes_cert/declledger.py.

Nothing outside tests/ may use them (tests/test_decide_wiring.py checks that): G3 has no second way to decide."""
from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import declledger  # noqa: E402
from gates.common import Report  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures"
FILES = {"g3_replay_31fe6529": "fd654ff443c5bbf2946a418b1f608122af4fcf75",
         "declledger_31fe6529": "574751e60d025db28f39b64fd50aeefeafcba73d"}


def load(name: str) -> Any:
    raw = (FIXTURES / f"{name}.py").read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == FILES[name], f"{name} is not the committed file"
    package = "custodes_cert." if name.startswith("declledger") else ""          # it imports its neighbors by a dot
    spec = importlib.util.spec_from_file_location(package + name, FIXTURES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[package + name] = mod
    spec.loader.exec_module(mod)
    return mod


DL = load("declledger_31fe6529")
G3 = load("g3_replay_31fe6529")
G3.declledger = DL


def ledger(lg: declledger.Ledger) -> Any:
    """The same ledger as the old module's class: same tables, no file looked at yet."""
    return DL.Ledger(lg.store, lg.head, lg.certs, lg.revoked, lg.batches, lg.units, lg.pathb)


def plan(lg: declledger.Ledger, node_deps: dict[str, set[str]]) -> Any:
    """hits, misses (with the reason) and findings."""
    return DL.plan(ledger(lg), node_deps)


def reuse_problem(lg: declledger.Ledger, key: str) -> str | None:
    return cast("str | None", ledger(lg).reuse_problem(key))


def release_covered(lg: declledger.Ledger, key: str) -> bool:
    return bool(G3.release_covered(ledger(lg), key))


def release_hits(lg: declledger.Ledger, node_deps: dict[str, set[str]], hits: set[str]) -> set[str]:
    return cast("set[str]", G3.release_hits(ledger(lg), node_deps, hits))


def kernel_verdicts(lean: tuple[int, str], nanoda: tuple[int, str], decls: int) -> tuple[str, str]:
    """The lines of check_export that judged the two kernels, run as they stood there."""
    text = (FIXTURES / "g3_replay_31fe6529.py").read_text(encoding="utf-8")
    part = text[text.index("    out = r.stdout + r.stderr\n    lc_verdict"):text.index("    copy_unchanged(export, ")]
    env: dict[str, object] = {**vars(G3), "rep": Report("G3"), "label": "u", "info": {"decls": [()] * decls},
                              "r": subprocess.CompletedProcess([], lean[0], lean[1], ""),
                              "rn": subprocess.CompletedProcess([], nanoda[0], nanoda[1], "")}
    exec("if True:\n" + part, env)
    return str(env["lc_verdict"]), str(env["nd_verdict"])


