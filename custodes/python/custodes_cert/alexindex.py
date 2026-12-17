"""Cert Library of Alexandria, phase 3b (first half): the declaration index and its trust seed.

    python -m custodes_cert.alexindex build [--physcheck DIR] [--out FILE]
    python -m custodes_cert.alexindex label NAME

`build` runs the metaprogram gates/replay/AlexandriaIndex.lean (`lean --run`, the model of the G2 and G4
metaprograms) on the built environment of `Custodes` (which brings the Mathlib modules it imports) and, when a
built Physlib cross-check project is named (`--physcheck`, its `lake env`), on `PhysCheck` for the Physlib
modules. It writes `index.jsonl` in the Alexandria store ($CUSTODES_ALEXANDRIA, else ~/.cache/custodes/alexandria),
never in the checkout: a header line, then one line per declaration with its name, module, package, kind, type
hash and label.

Labels. Every entry is `indexed`: found, not checked. The seed may label an entry `kernel+replay` only if a G3 run
record in the store (`g3_runs/*.json`, schema custodes.g3run/1) names a closure hash and PASS from both kernels
(leanchecker and nanoda), its pins equal the current pins, and its closure lists the declaration. Nothing is
inferred from a library's reputation: a Mathlib or Physlib declaration with no such record stays `indexed`."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import api, schema

INDEX_SCHEMA = "custodes.alexindex/1"
RUN_SCHEMA = "custodes.g3run/1"
DRIVER_REL = Path("gates") / "replay" / "AlexandriaIndex.lean"
LABELS = ("indexed", "kernel+replay")
# module prefix -> package, longest prefix first
PACKAGES = (("Custodes", "Custodes"), ("PhysCheck", "PhysCheck"), ("Physlib", "Physlib"), ("PhysLean", "Physlib"),
            ("Mathlib", "Mathlib"), ("Batteries", "Batteries"), ("Aesop", "aesop"), ("Qq", "Qq"),
            ("ProofWidgets", "proofwidgets"), ("Plausible", "plausible"), ("ImportGraph", "importGraph"),
            ("LeanSearchClient", "LeanSearchClient"), ("Init", "Lean core"), ("Std", "Lean core"),
            ("Lean", "Lean core"), ("Lake", "Lean core"))


def package(module: str) -> str:
    for pre, pkg in PACKAGES:
        if module == pre or module.startswith(pre + "."):
            return pkg
    return "other"


def _lake_env_run(host: Path, out: Path, modules: list[str], timeout: int = 7200) -> tuple[int, str]:
    driver = api.root() / DRIVER_REL
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.elan' / 'bin'}:{env.get('PATH', '')}"
    r = subprocess.run(["lake", "env", "lean", "--run", str(driver), str(out), *modules], cwd=host,
                       capture_output=True, text=True, timeout=timeout, env=env, stdin=subprocess.DEVNULL)
    return r.returncode, (r.stdout + r.stderr)[-2000:]


def read_raw(path: Path) -> Iterator[dict[str, Any]]:
    """Entries of a metaprogram output file; raises if the closing count is missing or wrong."""
    n = 0
    end: int | None = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            o: dict[str, Any] = json.loads(line)
            if "end" in o:
                end = int(o["end"])
                break
            n += 1
            yield o
    if end is None or end != n:
        raise RuntimeError(f"{path}: truncated index output ({n} lines, end marker {end})")


def current_pins(lean_dir: Path, physcheck: Path | None) -> dict[str, str]:
    """The pins a G3 run record must match: toolchain, Mathlib commit, Physlib commit (if any), G3 binary pins."""
    from . import lemmacert
    return lemmacert.env_pins(lean_dir, physcheck)


def load_run_records(store: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in sorted((store / "g3_runs").glob("*.json")):
        try:
            o: object = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if schema.is_obj(o):
            rec: dict[str, Any] = {str(k): v for k, v in o.items()}
            rec["_file"] = p.name
            out.append(rec)
    return out


def record_ok(rec: dict[str, Any], pins: dict[str, str]) -> tuple[bool, str]:
    """Whether a G3 run record may seed `kernel+replay`, and why not."""
    if rec.get("schema") != RUN_SCHEMA:
        return False, f"schema {rec.get('schema')!r} is not {RUN_SCHEMA}"
    if not re.fullmatch(r"[0-9a-f]{64}", str(rec.get("closure_sha256", ""))):
        return False, "names no closure hash"
    if rec.get("leanchecker") != "PASS" or rec.get("nanoda") != "PASS":
        return False, f"kernels: leanchecker {rec.get('leanchecker')!r}, nanoda {rec.get('nanoda')!r} (both PASS needed)"
    rp: object = rec.get("pins")
    if not schema.is_obj(rp):
        return False, "records no pins"
    rpins: dict[str, Any] = {str(k): v for k, v in rp.items()}
    # every pin the record carries must equal the current one; a library the record's closure did not use
    # ("not used") constrains nothing, and a current pin the record lacks is a difference
    diff = sorted(k for k in set(rpins) | set(pins) if k != "closure_sha256" and rpins.get(k) != "not used"
                  and str(rpins.get(k)) != pins.get(k))
    if diff:
        return False, "pins differ from the current ones: " + ", ".join(diff)
    if rpins.get("closure_sha256") != rec.get("closure_sha256"):
        return False, "the record's pins name another closure hash"
    if not isinstance(rec.get("decls"), list):
        return False, "lists no closure"
    return True, ""


def seed(store: Path, pins: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """name -> closure hash of a valid G3 run record whose closure lists it; plus notes on refused records."""
    replayed: dict[str, str] = {}
    notes: list[str] = []
    for rec in load_run_records(store):
        ok, why = record_ok(rec, pins)
        if not ok:
            notes.append(f"{rec['_file']}: not used ({why})")
            continue
        for n in rec["decls"]:
            replayed[str(n)] = str(rec["closure_sha256"])
    return replayed, notes


def label(name: str, replayed: dict[str, str]) -> str:
    return "kernel+replay" if name in replayed else "indexed"


def build(physcheck: Path | None, out: Path | None = None) -> dict[str, Any]:
    st = api.store_dir()
    st.mkdir(parents=True, exist_ok=True)
    out = out or st / "index.jsonl"
    lean_dir = api.root() / "lean"
    t0 = time.monotonic()
    runs: list[tuple[str, Path, list[str], set[str] | None]] = [("custodes", lean_dir, ["Custodes"], None)]
    if physcheck is not None:
        runs.append(("physcheck", physcheck, ["PhysCheck"], {"Physlib"}))
    pins = current_pins(lean_dir, physcheck)
    replayed, notes = seed(st, pins)
    counts: dict[str, int] = {}
    labels = {"indexed": 0, "kernel+replay": 0}
    seen: set[str] = set()
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as w:
        w.write(json.dumps({"schema": INDEX_SCHEMA, "pins": pins, "sources": [
            {"name": n, "host": str(h), "modules": m, "packages_taken": sorted(k) if k else "all"}
            for n, h, m, k in runs], "seed_notes": notes}) + "\n")
        for name, host, mods, keep in runs:
            raw = st / f"index-raw-{name}.jsonl"
            rc, tail = _lake_env_run(host, raw, mods)
            if rc != 0:
                raise RuntimeError(f"index metaprogram failed on {host} ({mods}): {tail}")
            for o in read_raw(raw):
                pkg = package(str(o["module"]))
                if keep is not None and pkg not in keep:
                    continue
                n = str(o["name"])
                if n in seen:
                    continue
                seen.add(n)
                lab = label(n, replayed)
                labels[lab] += 1
                counts[pkg] = counts.get(pkg, 0) + 1
                row = {"name": n, "module": o["module"], "package": pkg, "kind": o["kind"],
                       "type_hash": o["type_hash"], "internal": o["internal"], "label": lab}
                if lab == "kernel+replay":
                    row["closure_sha256"] = replayed[n]
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
            raw.unlink()
    os.replace(tmp, out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    return {"index": str(out), "sha256": sha, "entries": len(seen), "by_package": counts, "labels": labels,
            "seed_notes": notes, "seconds": round(time.monotonic() - t0, 1)}


def lookup(name: str, index: Path | None = None) -> dict[str, Any] | None:
    p = index or api.store_dir() / "index.jsonl"
    with open(p, encoding="utf-8") as f:
        next(f)
        for line in f:
            if f'"name": {json.dumps(name, ensure_ascii=False)},' in line:
                o: dict[str, Any] = json.loads(line)
                return o
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.alexindex", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--physcheck", type=Path, help="a built physcheck Lake project (its Physlib is indexed)")
    b.add_argument("--out", type=Path)
    lb = sub.add_parser("label")
    lb.add_argument("name")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(json.dumps(build(a.physcheck, a.out), indent=1))
        return 0
    o = lookup(a.name)
    print(json.dumps(o))
    return 0 if o else 1


if __name__ == "__main__":
    sys.exit(main())
