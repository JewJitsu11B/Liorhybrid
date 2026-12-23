#!/usr/bin/env python3
"""Promote lemma certificates from the Alexandria cache into the committed library (custodes_cert.library).

    python tools/library_promote.py --key KEY [--store DIR] [--out DIR] [--pinset P]

Only from a signed run: a certificate is promoted only if the cache holds the G3 run record that produced it
(g3_runs/<closure sha256>.json, both kernels PASS, the same pins, the declaration among those checked), it audits
clean, and it holds the hash of itself, without which an edit could not be seen. Every written file and INDEX.jsonl is
signed with KEY (namespace custodes.lemmacert/1). Without a key nothing is written. The key must lie outside the
checkout. The result is a diff of library/ for review; this tool never commits."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import alexindex, api, lemmacert, library, sign  # noqa: E402


def promotable(store: Path) -> tuple[list[dict[str, Any]], list[str]]:
    runs = {str(r.get("closure_sha256")): r for r in alexindex.load_run_records(store)}
    ok: list[dict[str, Any]] = []
    skipped: list[str] = []
    for p in sorted((store / "lemmas").glob("*.json")):
        c: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        pins = {str(k): str(v) for k, v in c.get("pins", {}).items()}
        rec = runs.get(pins.get("closure_sha256", ""))
        why = lemmacert.audit(c)
        if "record_sha256" not in c:        # made before v0.1.9, or taken out
            why.append("no record_sha256, so an edit could not be seen; certify it again, the key stays")
        if rec is None:
            why.append("no G3 run record for its closure in the cache")
        elif not alexindex.record_ok(rec, {k: v for k, v in pins.items() if k != "closure_sha256"})[0]:
            why.append("its G3 run record does not show both kernels' PASS under these pins")
        elif c.get("decl") not in rec["decls"]:
            why.append("its G3 run record does not name the declaration among those the kernels checked")
        if why:
            skipped.append(f"{p.name}: {'; '.join(why)}")
        else:
            ok.append(c)
    return ok, skipped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--key", required=True, type=Path, help="signing key, outside every checkout")
    ap.add_argument("--store", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "library")
    ap.add_argument("--pinset")
    a = ap.parse_args(argv)
    key = a.key.expanduser().resolve()
    if key.is_relative_to(ROOT.resolve()) or not key.is_file():
        print(f"refused: key {key} missing or inside the checkout")
        return 2
    certs, skipped = promotable(a.store or api.store_dir())
    groups: dict[str, list[dict[str, Any]]] = {}
    for c in certs:
        groups.setdefault(library.pinset({str(k): str(v) for k, v in c["pins"].items()}), []).append(c)
    written: list[str] = []
    try:
        for ps, cs in sorted(groups.items()):
            if a.pinset is None or ps == a.pinset:
                written.append(str(library.write_pinset(cs, a.out, key)))
    except (sign.SignError, ValueError) as e:
        print(f"refused: {e}")
        return 2
    print(json.dumps({"written": written, "skipped": skipped}, indent=1))
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
