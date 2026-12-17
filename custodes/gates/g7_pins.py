"""G7: reproducibility pins.

- lean-toolchain equals the target's declared toolchain (and custodes' own, when paired);
- every [[require]] in lakefile.toml pins a 40-hex commit or a version tag (vX.Y.Z), never a branch;
- every manifest package is pinned to a 40-hex commit, and a direct requirement's manifest
  inputRev equals the lakefile rev (else `lake update` would move it);
- when paired with custodes' Lean project, shared packages are at the same commit on both sides;
- a `path` requirement is allowed only into the paired custodes project (whose own pins this gate
  checks), never elsewhere;
- declared Python packages are installed at exactly the declared versions.
"""
from __future__ import annotations

import json
import os
import re
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import GateError, Report, Table, load_target, main_wrapper, target_arg, toml_loads  # noqa: E402

SHA = re.compile(r"^[0-9a-f]{40}$")
TAG = re.compile(r"^v\d+(\.\d+)*(-rc\d+)?$")


def lean_project_checks(rep: Report, proj: Path, label: str, toolchain: str | None,
                        path_ok: Path | None = None) -> dict[str, str]:
    tc = proj / "lean-toolchain"
    if not tc.exists():
        rep.fail(f"{label}: no lean-toolchain"); return {}
    have = tc.read_text().strip()
    if toolchain and have != toolchain:
        rep.fail(f"{label}: lean-toolchain is {have!r}, declared {toolchain!r}")
    lf = proj / "lakefile.toml"
    if not lf.exists():
        rep.fail(f"{label}: no lakefile.toml (lakefile.lean is not auditable here)"); return {}
    cfg = toml_loads(lf.read_text())
    mf = proj / "lake-manifest.json"
    if not mf.exists():
        rep.fail(f"{label}: no lake-manifest.json"); return {}
    man: dict[str, Table] = {p["name"]: p for p in json.loads(mf.read_text())["packages"]}
    requires: list[Table] = cfg.get("require", [])
    for req in requires:
        name: str | None = req.get("name")
        rev: str | None = req.get("rev")
        if "path" in req:
            tgt = Path(os.path.normpath(proj.resolve() / req["path"]))   # lexical: .lake may be a symlink
            if path_ok is None or not (tgt == path_ok or path_ok in tgt.parents):
                rep.fail(f"{label}: require {name} is a path outside the paired custodes project")
            continue
        if not rev:
            rep.fail(f"{label}: require {name} has no rev"); continue
        if not (SHA.match(rev) or TAG.match(rev)):
            rep.fail(f"{label}: require {name} rev {rev!r} is not a commit or version tag")
        m = man.get(name) if name is not None else None
        if m is None:
            rep.fail(f"{label}: require {name} missing from manifest"); continue
        if m.get("inputRev") != rev:
            rep.fail(f"{label}: {name} manifest inputRev {m.get('inputRev')!r} != lakefile rev {rev!r}")
        if SHA.match(rev) and m.get("rev") != rev:
            rep.fail(f"{label}: {name} manifest rev {m.get('rev')} != pinned {rev}")
    for name, m in man.items():
        if m.get("type") == "path":
            continue   # checked above: only into the paired project, whose pins are checked
        if not SHA.match(m.get("rev", "")):
            rep.fail(f"{label}: manifest package {name} not pinned to a commit ({m.get('rev')!r})")
    return {n: m["rev"] for n, m in man.items() if m.get("type") != "path"}


def gate() -> int:
    t = load_target(target_arg())
    rep = Report("G7")
    lean = t.lean()
    if "project" not in lean:
        raise GateError("target has no lean.project")
    tc: str | None = lean.get("toolchain")
    pair: str | None = t.cfg.get("pairing", {}).get("custodes_lean")
    revs = lean_project_checks(rep, t.root / lean["project"], "target", tc,
                               (t.root / pair).resolve() if pair else None)
    if pair:
        crevs = lean_project_checks(rep, t.root / pair, "custodes", tc)
        for n in sorted(set(revs) & set(crevs)):
            if revs[n] != crevs[n]:
                rep.fail(f"pairing: {n} at {revs[n][:10]} in target but {crevs[n][:10]} in custodes")
        if "mathlib" not in crevs:
            rep.fail("pairing: custodes Lean project does not resolve mathlib")
    pins: dict[str, str] = t.cfg.get("python", {}).get("requires", {})
    for pkg, want in pins.items():
        try:
            have = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            rep.fail(f"python: {pkg} not installed (want {want})"); continue
        if have != want:
            rep.fail(f"python: {pkg} {have} installed, pinned {want}")
    rep.note(f"lean packages pinned: {len(revs)}")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G7", gate)
