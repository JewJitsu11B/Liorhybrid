#!/usr/bin/env python3
"""Reuse forecast: before a run, what it will reuse, reuse by compat, or recompute, and why. Informational, never a
gate (owner, 19 December 2026): the run itself reuses what is justified, recomputes what is necessary, and its
report shows the actual decisions (custodes_cert/reuseforecast.py).

    python tools/reuse_forecast.py [--root DIR] [--targets custodes,physcheck,liorhybrid] [--out FILE] [--no-save]

For every G3 target with a [replay] section it lists each unit (library, certificate, standalone-file batch) and
each path B module, and for the self-test its mode (sampled when steps.toml passes --sample or a full run is
recorded under its key or accepted by compat, else full). The ledger is opened and verified exactly as G3 opens
it (signed head, chain, allowed signers with revocation, checkpoints); nothing is locked or written in it. The
forecast is bound to its execution context (commit, tree hash, interpreter, Lean binaries, lock file, locked
packages by content, ledger head) and is saved to $CUSTODES_REUSE_FORECAST (default
~/.cache/custodes/forecast/latest.json) unless --no-save; a run that starts on another context reports it STALE. It describes a default (non-release) run: a --release run is
cold at unit level (CUSTODES_COLD=1, A30) and the compat layer is off in it.

Standalone-file batches: G3 groups files into batches by the names they define, which needs each file compiled
(ModuleNames.lean); the forecast compiles nothing, so it classifies each file's path B module and reports the
file units by count, with the reason that decides them all when one does (no code version eligible for compat
and no unit record under a new-scheme key)."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import declledger, keycompat, reuseforecast  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from gates.common import CUSTODES, Table, lib_modules, load_target, toml_loads  # noqa: E402
from tools import selftest_sample as ss  # noqa: E402

Row = dict[str, object]


def g3_rows(c: keycompat.G3Compat, target: Path) -> list[Row]:
    t = load_target(str(target))
    cfg = cast(Table, t.cfg.get("replay") or {})
    lean = t.lean()
    host = t.root / str(lean["project"]) if lean.get("mode", "project") == "project" else CUSTODES / "lean"
    rows: list[Row] = []

    def unit(label: str, uhost: Path, mods: list[str], srcs: dict[str, str]) -> None:
        k = g3.unit_key(label, uhost, mods, srcs)
        o = keycompat.classify_unit(c, label, k, c.unit_doc(uhost, mods, srcs))
        rows.append({"target": t.name, "kind": "unit", "item": label, "key": k, "status": o.status,
                     "reason": o.reason})
        pathb(label, uhost, mods, srcs)

    def pathb(label: str, uhost: Path, mods: list[str], srcs: dict[str, str]) -> None:
        keys = g3.pathb_keys(uhost, mods, srcs)
        docs = c.pathb_docs(uhost, mods, srcs)
        for m, k in keys.items():
            o = keycompat.classify_pathb(c, m, k, docs[m], m)
            rows.append({"target": t.name, "kind": "path B", "item": f"{label}: {m}", "key": k, "status": o.status,
                         "reason": o.reason})

    if cfg.get("library"):
        mods = sorted(lib_modules(t))
        unit(f"library ({len(mods)} modules)", host, mods, {})
    files = [p for pat in cast(list[str], cfg.get("files", [])) for p in sorted(t.root.glob(pat))]
    if files:
        mods = [f"G3File{i}" for i in range(len(files))]
        srcs = {m: p.read_text(encoding="utf-8") for m, p in zip(mods, files)}
        pathb("standalone files", host, mods, srcs)
        direct = [k for k in c.lg.units if c.lg.unit_alive(k) is not None]
        reason = ("batch composition needs compiling (not done); no code version is eligible for compat "
                  f"({len(c.versions)} committed versions, none with today's checking code)"
                  if not c.eligible else "batch composition needs compiling (not done): decided at run time")
        rows.append({"target": t.name, "kind": "unit", "item": f"standalone-file batches ({len(files)} files)",
                     "key": "", "status": keycompat.RECOMPUTE if not c.eligible else "unknown",
                     "reason": reason + f"; {len(direct)} live unit records in the ledger"})
    if cfg.get("certs"):
        from custodes_cert import emit, heartbeats
        certs = sorted(q for d in cast(list[str], cast(Table, t.cfg.get("certs", {})).get("dirs", []))
                       for q in (t.root / d).glob("*.json"))
        for i, p in enumerate(certs):
            try:
                declared = heartbeats.declared(p)
            except heartbeats.HeartbeatError as e:
                rows.append({"target": t.name, "kind": "unit", "item": f"cert {p.name}", "key": "",
                             "status": keycompat.RECOMPUTE, "reason": f"heartbeat declaration refused: {e}"})
                continue
            src, _ = emit.emit(json.loads(p.read_text()), max_heartbeats=declared)
            mod = f"G3Cert{i}"
            unit(f"cert {p.name}", CUSTODES / "lean", [mod], {mod: src})
    return rows


MODE = ("default (non-release) run. A --release run is cold at unit level: it sets CUSTODES_COLD=1 (A30), which "
        "refuses unit reuse receipts and the pass ledger, and the compat layer is off in a release; this forecast "
        "does not describe a release run")


def step_command(root: Path, step: str) -> list[str]:
    doc = toml_loads((root / "steps.toml").read_text(encoding="utf-8"))
    for s in cast(list[dict[str, object]], doc.get("step") or []):
        if s.get("id") == step:
            return [str(x) for x in cast(list[object], s.get("command") or [])]
    return []


def selftest_row(root: Path) -> Row:
    inputs = ss.key_inputs(root)
    key = ss.key_of(inputs)
    ok, why = ss.full_run_recorded(root, inputs)
    if "--sample" in step_command(root, "selftest_advanced"):
        return {"target": "self-test", "kind": "self-test", "item": "selftest_advanced", "key": key,
                "status": "sampled", "reason": "sampled run (--sample in steps.toml: proof of install); "
                f"full-run record: {why}"}
    status = (keycompat.COMPAT if "compat" in why else keycompat.REUSED) if ok else keycompat.RECOMPUTE
    return {"target": "self-test", "kind": "self-test", "item": "selftest_advanced", "key": key, "status": status,
            "reason": ("sampled run: " if ok else "full run: ") + why
            + ("" if ok else "; a release run records no full run, so every release runs it full until a "
               "non-release full run is recorded")}


def counts(rows: list[Row]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        k = f"{r['target']} {r['kind']}"
        d = out.setdefault(k, {})
        d[str(r["status"])] = d.get(str(r["status"]), 0) + 1
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python tools/reuse_forecast.py", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--targets", default="", help="comma-separated target names (default: every [replay] target)")
    ap.add_argument("--out", type=Path, default=None, help="also write the forecast JSON here")
    ap.add_argument("--no-save", action="store_true", help="do not save it as the latest forecast")
    ap.add_argument("--no-selftest", action="store_true")
    a = ap.parse_args(argv)
    root: Path = a.root.resolve()
    st = declledger.store_dir(root)
    lg = declledger.open_ledger(st, root, declledger.checkpoints(st, root))      # read-only: no lock, no write
    c = keycompat.G3Compat.build(g3, lg, st)
    rows: list[Row] = []
    wanted = {x for x in a.targets.split(",") if x}
    for tf in sorted((root / "targets").glob("*.toml")):
        if wanted and tf.stem not in wanted:
            continue
        if "[replay]" not in tf.read_text(encoding="utf-8"):
            continue
        rows += g3_rows(c, tf)
    if not a.no_selftest:
        rows.append(selftest_row(root))
    pk = ss.package_contents(ss.locked_names(root))
    doc: dict[str, object] = {
        "schema": reuseforecast.SCHEMA, "made": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "context": reuseforecast.context(root, pk, st), "mode": MODE, "compat": c.summary(),
        "code_versions": [{"commit": v.commit, "eligible": v.new_hash == c.current, "changed": list(v.changed)}
                          for v in c.versions],
        "ledger": {"units": len(lg.units), "pathb": len(lg.pathb), "certs": len(lg.certs)},
        "counts": counts(rows), "rows": rows}
    print(f"reuse forecast (informational, never a gate): {c.summary()}")
    print(f"mode: {MODE}")
    print(f"ledger: {len(lg.units)} unit records, {len(lg.pathb)} path B records, {len(lg.certs)} certified keys")
    for k, d in counts(rows).items():
        print(f"  {k}: " + ", ".join(f"{n} {s}" for s, n in sorted(d.items())))
    reasons: dict[str, int] = {}
    for r in rows:
        if r["status"] != keycompat.REUSED:
            rk = f"{r['target']} {r['kind']}: {r['status']}: {str(r['reason'])[:400]}"
            reasons[rk] = reasons.get(rk, 0) + 1
    for rk, n in sorted(reasons.items()):
        print(f"  {n} x {rk}")
    text = json.dumps(doc, indent=1) + "\n"
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")
    if not a.no_save:
        fp = reuseforecast.forecast_path()
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
