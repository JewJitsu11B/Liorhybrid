"""Declaration certificates (custodes.declcert/1, v0.1.8 decision 6 as amended), as a gate G0 can test: the
same code G3 uses (python/custodes_cert/declcert.py: compute_keys, write_bundle, Index.load,
release_findings) on one planted case.

Usage: python3 gates/declcert_check.py --case CASE/case.toml

A case gives a small closure as it was certified and the changes the checking run sees. The script writes the
bundle from the certified closure with declcert.write_bundle into a temporary store outside the checkout,
signs it with a throwaway key made in a temporary folder (no private key is ever committed), recomputes the
keys of the closure as the checking run sees it, and runs the release check on the imported cone.

    [case]
    release = true          # a release run: only bundles written in this run count
    sign = "good"           # good: signed by a key allowed custodes.declcert/1; none: unsigned;
                            # foreign: signed by a key not in keys/allowed_signers
    after_sign = "forge"    # optional: rewrite the bundle from the changed closure after signing (forgery)
    bundle_run = "this"     # this | older: the run the bundle was written in
    store = "temp"          # temp | checkout (a bundle folder inside the checkout, which must be refused)
    roots = ["r"]           # the unit's roots; the cone is the closure minus these
    cone = ["g"]            # optional: check only these names
    [[certified]]           # one row per declaration: name, kind, type_hash, value_hash, deps, block (optional)
    [[changed]]             # optional: name plus the fields that differ in the checking run

Exit 0 every cone declaration certified, 1 not (each refusal names its reason)."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GateError, Report, Table, main_wrapper, toml_loads  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import declcert, sign  # noqa: E402

TOOLCHAIN = "leanprover/lean4:v4.35.0"
PINS = {p: hashlib.sha256(p.encode()).hexdigest() for p in declcert.PIN_NAMES}   # stand-ins, fixed per case
RUNS = {"this": "run-this", "older": "run-older"}


def name(s: str) -> declcert.Name:
    return tuple(s.split("."))


def closure(rows: list[Table], changed: list[Table]) -> dict[declcert.Name, declcert.Facts]:
    over = {str(c["name"]): c for c in changed}
    out: dict[declcert.Name, declcert.Facts] = {}
    for r in rows:
        r = {**r, **over.get(str(r["name"]), {})}
        n = name(str(r["name"]))
        out[n] = declcert.Facts(str(r["kind"]), str(r["type_hash"]), str(r["value_hash"]),
                                frozenset(name(str(b)) for b in r.get("block", [str(r["name"])])),
                                frozenset(name(str(d)) for d in r.get("deps", [])))
    return out


def keygen(d: Path, label: str) -> tuple[Path, str]:
    key = d / label
    r = subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", label, "-f", str(key)],
                       capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=False)
    if r.returncode != 0:
        raise GateError(f"ssh-keygen failed: {r.stderr.strip()[-300:]}")
    return key, key.with_suffix(".pub").read_text(encoding="utf-8").strip()


def write(store: Path, facts: dict[declcert.Name, declcert.Facts], run: str, closure_sha: str) -> Path:
    keys = declcert.compute_keys(facts, TOOLCHAIN, PINS)
    header: Table = {"unit": "fixture", "run": run, "toolchain": TOOLCHAIN, "pins": PINS, "packages": {},
                     "closure_sha256": closure_sha, "leanchecker": "PASS", "nanoda": "PASS", "mode": "release",
                     "roots": [], "date": "2026-12-17T00:00:00Z"}
    return declcert.write_bundle(store, CUSTODES, header, facts, keys)


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    cp = Path(a.case).resolve()
    cfg = toml_loads(cp.read_text(encoding="utf-8"))
    c: Table = cfg.get("case", {})
    rep = Report("DECLCERT")
    rows: list[Table] = cfg.get("certified", [])
    old = closure(rows, [])
    new = closure(rows, cfg.get("changed", []))
    roots = {name(str(r)) for r in c.get("roots", [])}
    closure_sha = hashlib.sha256(cp.parent.name.encode()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="declcert-case-") as tds:
        td = Path(tds)
        store = (cp.parent / "store_inside_checkout") if c.get("store") == "checkout" else td / "store"
        try:
            bundle = write(store, old, RUNS[str(c.get("bundle_run", "this"))], closure_sha)
        except declcert.DeclCertError as e:
            rep.fail(str(e))
            return rep.finish()
        root = td / "root"
        (root / "keys").mkdir(parents=True)
        kd = td / "k"
        kd.mkdir()
        good, good_pub = keygen(kd, "declcert-fixture")
        _, other_pub = keygen(kd, "declcert-other")
        allowed = other_pub if c.get("sign") == "foreign" else good_pub
        (root / "keys" / "allowed_signers").write_text(
            f'declcert@fixture namespaces="{sign.NAMESPACES[declcert.KIND]}" {allowed}\n', encoding="utf-8")
        if c.get("sign", "good") in ("good", "foreign"):
            sign.sign(bundle, good, declcert.KIND)
        if c.get("after_sign") == "forge":
            sig = sign.sig_path(bundle).read_bytes()
            bundle = write(store, new, RUNS[str(c.get("bundle_run", "this"))], closure_sha)
            sign.sig_path(bundle).write_bytes(sig)
        index = declcert.Index.load([bundle], root, RUNS["this"] if c.get("release", True) else None)
        keys = declcert.compute_keys(new, TOOLCHAIN, PINS)
        want = [name(str(n)) for n in c.get("cone", [])] or [n for n in keys if n not in roots]
        findings, summary = declcert.release_findings([("fixture", {n: keys[n] for n in want})], index)
        for f in findings:
            rep.fail(f)
        rep.note(summary)
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("DECLCERT", gate)
